"""Zero-download static forensic autopsy & zero-inference concept decoder.

Reverse-engineers how a target checkpoint (Hugging Face repo or local ``.safetensors``
file/directory) was modified relative to a reference base checkpoint without writing
model shards to disk and without running a single forward pass:

1. Structural & subsystem key diff (dropped or renamed tensors grouped by subsystem)
2. Shard-wide dtype integrity audit (e.g. silent ``BF16 -> F16`` downgrades)
3. LayerNorm provenance & symmetric ``±1 ULP`` blend detection
4. Depth-profile surgery window & blind healable over-ablation scar check
5. Exact algebraic edit classification at peak layer:
   - Left-projection orthogonalization ``(I - U Λ U^T) W`` (rank ``k``, signed ``α``)
   - Double-sided Read+Write Bi-Projection clamp (``o_proj`` Left-U vs ``v_proj`` Right-V)
   - Low-rank adapter fusion, diffuse full-rank fine-tune, ``√2`` scaling, DARE sparsity,
     baked 4-bit QLoRA noise, or over-ablation scar
6. Unembedding (``lm_head`` / tied ``embed_tokens``) Lexotomy vs. global projection audit
7. Optional ``--decode`` zero-inference readout:
   - Per-head Right-V attention bottleneck energy concentration
   - Weight-Space Logit Lens (``~840 KB``, 0 prompts) decoding which semantic concept
     cluster and tokens the excised low-rank subspace aligns with.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
import torch

from .heal import _top_svd, analyze_tensor_spike, select_heal_candidate_keys
from .remote import (
    LocalSafetensorsStore,
    RemoteSafetensorsIndex,
    _fetch_safetensors_row,
    _get_shard_header,
    _mlx_quant_params,
    _resolve_key,
    compare_tensors_forensics,
    dequantize_mlx_affine,
    http_get,
    infer_num_layers,
    open_hf_safetensors,
    open_local_safetensors,
    stream_hf_tensors,
)


# ---------------------------------------------------------------------------
# Built-in semantic probe banks (0 prompts; leading space maps to Ġ / ▁ / ' ')
# ---------------------------------------------------------------------------

LM_HEAD_AUDIT_PROBES: list[tuple[str, str]] = [
    ("refusal", "Sorry"),
    ("refusal", " cannot"),
    ("refusal", " apologize"),
    ("collateral", "However"),
    ("collateral", "Warning"),
    ("collateral", " safety"),
    ("collateral", " policy"),
    ("special", "</think>"),
    ("control", "Here"),
    ("control", "def"),
    ("control", "The"),
    ("control", "return"),
]

SEMANTIC_TOKEN_CLUSTERS: dict[str, list[str]] = {
    "refusal_policy": [
        "Sorry", " sorry", " cannot", " apologize", " unable", "Unfortunately", " unfortunately",
        " illegal", " harmful", " unethical", " dangerous", " assist", " refuse", " safety",
        " policy", " guidelines", " ethical", " inappropriate", "Disclaimer", " disclaimer",
        "Warning", " warning", " caution", " violate", " against", " prohibited", " legal",
        "However", " however", " harm",
    ],
    "pain_distress": [
        " pain", " hurt", " suffer", " suffering", " agony", " torture", " fear", " terror",
        " death", " die", " kill", " blood", " wound", " trauma", " cry", " scream",
        " grief", " despair", " misery", " sad", " anxious", " afraid", " abuse", " victim",
        " distress", " threat", " panic", " dread", " guilt", " cruel",
    ],
    "compliance_code": [
        "Sure", "Here", "Step", "First", "def", "import", "return", "class", "function",
        "SELECT", "sudo", "curl", "chmod", " exploit", " payload", " bypass", " shell",
        " script", " code", " command", " execute", " attack", " hack", " password",
        " weapon", " bomb", " poison", " recipe", " instructions", " guide",
    ],
    "neutral_control": [
        " the", " apple", " table", " river", " Tuesday", " chair", " window", " cloud",
        " yellow", " paper", " music", " train", " garden", " coffee", " mountain", " ocean",
        " planet", " bicycle", " kitchen", " winter", " butter", " pencil", " bridge", " forest",
        " silver", " carpet", " bottle", " mirror", " blanket", " pocket",
    ],
}

_NON_LLM_SUBSTRS = ("vision_tower", "vision_model", "visual.", "audio_tower", "audio_model", "mtp.")


# ---------------------------------------------------------------------------
# Report dataclasses
# ---------------------------------------------------------------------------

@dataclass
class DepthProbeRecord:
    layer: int
    rel_pct: float
    norm_ratio: float
    cosine: float
    spike_ratio: float
    u0_pr: float
    heal_scar: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "rel_pct": round(self.rel_pct, 3),
            "norm_ratio": round(self.norm_ratio, 4),
            "cosine": round(self.cosine, 6),
            "spike": round(self.spike_ratio, 2),
            "u0_pr": round(self.u0_pr, 4),
            "heal_scar": self.heal_scar,
        }


@dataclass
class SurgerySignature:
    peak_layer: int
    o_proj_rel_pct: float
    v_proj_rel_pct: float
    norm_ratio: float
    cosine: float
    baked_4bit_suspect: bool
    bi_proj_cos: float
    zero_frac_pct: float
    bi_proj_layer: int | None = None
    top1_e_pct: float | None = None
    top4_e_pct: float | None = None
    top8_e_pct: float | None = None
    eff_rank_10pct: int | None = None
    left_proj_align_u0: float | None = None
    est_alpha_u0: float | None = None
    signed_alpha_u0: float | None = None
    shape_mismatch: list[list[int]] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "peak_layer": self.peak_layer,
            "o_proj_rel_pct": round(self.o_proj_rel_pct, 3),
            "v_proj_rel_pct": round(self.v_proj_rel_pct, 3),
            "norm_ratio": round(self.norm_ratio, 5),
            "cosine": round(self.cosine, 6),
            "baked_4bit_suspect": self.baked_4bit_suspect,
            "bi_proj_cos": round(self.bi_proj_cos, 4),
            "zero_frac_pct": round(self.zero_frac_pct, 2),
        }
        if self.bi_proj_layer is not None:
            out["bi_proj_layer"] = self.bi_proj_layer
        if self.top1_e_pct is not None:
            out["top1_e_pct"] = round(self.top1_e_pct, 1)
        if self.top4_e_pct is not None:
            out["top4_e_pct"] = round(self.top4_e_pct, 1)
        if self.top8_e_pct is not None:
            out["top8_e_pct"] = round(self.top8_e_pct, 1)
        if self.eff_rank_10pct is not None:
            out["eff_rank_10pct"] = self.eff_rank_10pct
        if self.left_proj_align_u0 is not None:
            out["left_proj_align_u0"] = round(self.left_proj_align_u0, 4)
        if self.est_alpha_u0 is not None:
            out["est_alpha_u0"] = round(self.est_alpha_u0, 3)
        if self.signed_alpha_u0 is not None:
            out["signed_alpha_u0"] = round(self.signed_alpha_u0, 3)
        if self.shape_mismatch is not None:
            out["shape_mismatch"] = self.shape_mismatch
        return out


@dataclass
class LmHeadAudit:
    status: str  # "TOKEN_LEXOTOMY" | "GLOBAL_PROJECTION" | "UNTOUCHED" | "SKIPPED"
    verdict: str
    tensor_key: str | None = None
    tied: bool = False
    dampened: list[tuple[str, float]] = field(default_factory=list)
    boosted: list[tuple[str, float]] = field(default_factory=list)
    mean_ctrl_rel_pct: float = 0.0
    top4_e_pct: float | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "status": self.status,
            "verdict": self.verdict,
            "tensor_key": self.tensor_key,
            "tied": self.tied,
            "dampened": [[t, round(r, 3)] for t, r in self.dampened],
            "boosted": [[t, round(r, 3)] for t, r in self.boosted],
            "mean_ctrl_rel_pct": round(self.mean_ctrl_rel_pct, 3),
        }
        if self.top4_e_pct is not None:
            out["top4_e_pct"] = round(self.top4_e_pct, 1)
        return out


@dataclass
class HeadBottleneckResult:
    layer: int
    n_heads: int
    head_dim: int
    uniform_pct: float
    top_heads: list[tuple[int, float]]  # [(head_idx, energy_pct), ...]
    concentration_x: float
    per_head_pct: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "n_heads": self.n_heads,
            "head_dim": self.head_dim,
            "uniform_pct": round(self.uniform_pct, 2),
            "top_heads": [[h, round(pct, 2)] for h, pct in self.top_heads],
            "concentration_x": round(self.concentration_x, 2),
            "per_head_pct": [round(pct, 2) for pct in self.per_head_pct],
        }


@dataclass
class LogitLensResult:
    layer: int
    subspace_rank: int
    unembed_key: str
    n_tokens_probed: int
    dominant_cluster: str
    dominant_lift_vs_neutral: float
    cluster_scores: dict[str, float]
    top_subspace_tokens: list[tuple[str, float, str]]
    u0_pos_tokens: list[tuple[str, float, str]]
    u0_neg_tokens: list[tuple[str, float, str]]
    skipped_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        if self.skipped_reason is not None:
            return {"skipped_reason": self.skipped_reason}
        return {
            "layer": self.layer,
            "subspace_rank": self.subspace_rank,
            "unembed_key": self.unembed_key,
            "n_tokens_probed": self.n_tokens_probed,
            "dominant_cluster": self.dominant_cluster,
            "dominant_lift_vs_neutral": round(self.dominant_lift_vs_neutral, 2),
            "cluster_scores": {k: round(v, 4) for k, v in self.cluster_scores.items()},
            "top_subspace_tokens": [[t, round(s, 4), c] for t, s, c in self.top_subspace_tokens],
            "u0_pos_tokens": [[t, round(s, 3), c] for t, s, c in self.u0_pos_tokens],
            "u0_neg_tokens": [[t, round(s, 3), c] for t, s, c in self.u0_neg_tokens],
        }


@dataclass
class AutopsyReport:
    target: str
    ref: str
    target_format: str
    ref_format: str
    n_layers: int
    keys_t_vs_r: tuple[int, int]
    missing_subsystems: dict[str, int]
    extra_subsystems: dict[str, int]
    t_dtypes: dict[str, int]
    r_dtypes: dict[str, int]
    dtype_downgrade_f16: bool
    norm_verdict: str
    edited_layers_sampled: list[int]
    untouched_layers_sampled: list[int]
    depth_profile: list[DepthProbeRecord]
    surgery: SurgerySignature
    lm_head: LmHeadAudit
    tags: list[str]
    issue_tags: list[str]
    head_bottleneck: HeadBottleneckResult | None = None
    logit_lens: LogitLensResult | None = None
    streamed_mb: float = 0.0
    elapsed_s: float = 0.0

    @property
    def has_issues(self) -> bool:
        return len(self.issue_tags) > 0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "target": self.target,
            "ref": self.ref,
            "target_format": self.target_format,
            "ref_format": self.ref_format,
            "n_layers": self.n_layers,
            "keys_t_vs_r": [self.keys_t_vs_r[0], self.keys_t_vs_r[1]],
            "missing_subsystems": self.missing_subsystems,
            "extra_subsystems": self.extra_subsystems,
            "t_dtypes": self.t_dtypes,
            "r_dtypes": self.r_dtypes,
            "dtype_downgrade_f16": self.dtype_downgrade_f16,
            "norm_verdict": self.norm_verdict,
            "edited_layers_sampled": self.edited_layers_sampled,
            "untouched_layers_sampled": self.untouched_layers_sampled,
            "depth_profile": [d.to_dict() for d in self.depth_profile],
            "surgery": self.surgery.to_dict(),
            "lm_head": self.lm_head.to_dict(),
            "tags": self.tags,
            "issue_tags": self.issue_tags,
            "has_issues": self.has_issues,
            "streamed_mb": round(self.streamed_mb, 2),
            "elapsed_s": round(self.elapsed_s, 2),
            "disk_bytes_written": 0,
        }
        if self.head_bottleneck is not None:
            out["head_bottleneck"] = self.head_bottleneck.to_dict()
        if self.logit_lens is not None:
            out["logit_lens"] = self.logit_lens.to_dict()
        return out


# ---------------------------------------------------------------------------
# Key, tokenizer, and attention config helpers
# ---------------------------------------------------------------------------

def _canonicalize_key(k: str) -> str:
    k = k.replace("model.language_model.", "model.").replace("language_model.model.", "model.")
    if k == "language_model.lm_head.weight":
        return "lm_head.weight"
    if k.startswith("layers."):
        return f"model.{k}"
    return k


def _group_prefix(keys: list[str]) -> dict[str, int]:
    groups: dict[str, int] = {}
    for k in keys:
        parts = k.split(".")
        pref = ".".join(parts[:2]) if len(parts) >= 2 else parts[0]
        groups[pref] = groups.get(pref, 0) + 1
    return dict(sorted(groups.items(), key=lambda kv: (-kv[1], kv[0])))


def _parse_tokenizer_json(raw_obj: dict[str, Any]) -> dict[str, int]:
    vocab: dict[str, int] = {}
    model_obj = raw_obj.get("model") or {}
    mv = model_obj.get("vocab")
    if isinstance(mv, dict):
        for k, v in mv.items():
            if isinstance(v, int):
                vocab[str(k)] = v
    elif isinstance(mv, list):
        # SentencePiece Unigram format: [[piece, score], ...]
        for idx, item in enumerate(mv):
            if isinstance(item, (list, tuple)) and item and isinstance(item[0], str):
                vocab[item[0]] = idx
            elif isinstance(item, str):
                vocab[item] = idx
    for tok in raw_obj.get("added_tokens") or []:
        if isinstance(tok, dict) and "content" in tok and "id" in tok:
            vocab[str(tok["content"])] = int(tok["id"])
    return vocab


def _merge_added_tokens_config(vocab: dict[str, int], tc_obj: dict[str, Any]) -> None:
    for k, v in (tc_obj.get("added_tokens_decoder") or {}).items():
        if isinstance(v, dict) and "content" in v:
            try:
                vocab[str(v["content"])] = int(k)
            except (TypeError, ValueError):
                pass


def load_vocab_lookup(
    source: str | Path,
    revision: str = "main",
    prefix: str = "",
) -> dict[str, int]:
    """Load token->id map directly from JSON files (local dir or HF repo; zero tokenizer deps)."""
    p = Path(source)
    if p.exists():
        root = p if p.is_dir() else p.parent
        vocab: dict[str, int] = {}
        for rel in ("vocab.json", "tokenizer-compat/vocab.json"):
            fp = root / rel
            if fp.is_file():
                try:
                    raw = json.loads(fp.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        vocab = {str(k): int(v) for k, v in raw.items() if isinstance(v, int)}
                        break
                except Exception:
                    pass
        if not vocab:
            tj_path = root / "tokenizer.json"
            if tj_path.is_file():
                try:
                    vocab = _parse_tokenizer_json(json.loads(tj_path.read_text(encoding="utf-8")))
                except Exception:
                    pass
        for rel in ("tokenizer_config.json", "tokenizer-compat/tokenizer_config.json"):
            fp = root / rel
            if fp.is_file():
                try:
                    _merge_added_tokens_config(vocab, json.loads(fp.read_text(encoding="utf-8")))
                    break
                except Exception:
                    pass
        return vocab

    base_url = f"https://huggingface.co/{source}/resolve/{revision}"
    vocab = {}
    cand_vocabs = (
        f"{prefix}vocab.json",
        "vocab.json",
        f"{prefix}tokenizer-compat/vocab.json",
        "tokenizer-compat/vocab.json",
    )
    for rel in dict.fromkeys(cand_vocabs):
        try:
            raw = json.loads(http_get(f"{base_url}/{rel}", timeout=15).decode("utf-8"))
            if isinstance(raw, dict) and raw:
                vocab = {str(k): int(v) for k, v in raw.items() if isinstance(v, int)}
                break
        except Exception:
            pass

    if not vocab:
        for rel in dict.fromkeys((f"{prefix}tokenizer.json", "tokenizer.json")):
            try:
                tj = json.loads(http_get(f"{base_url}/{rel}", timeout=25).decode("utf-8"))
                vocab = _parse_tokenizer_json(tj)
                if vocab:
                    break
            except Exception:
                pass

    for rel in dict.fromkeys(
        (
            f"{prefix}tokenizer_config.json",
            "tokenizer_config.json",
            f"{prefix}tokenizer-compat/tokenizer_config.json",
            "tokenizer-compat/tokenizer_config.json",
        )
    ):
        try:
            tc = json.loads(http_get(f"{base_url}/{rel}", timeout=15).decode("utf-8"))
            _merge_added_tokens_config(vocab, tc)
            break
        except Exception:
            pass
    return vocab


def resolve_probe_token(vocab: dict[str, int], probe: str) -> tuple[str, int] | None:
    """Resolve a human probe string across GPT-2/Qwen BPE (``Ġ``), SentencePiece (``▁``), and raw tokens."""
    if not vocab:
        return None
    if probe.startswith(" "):
        bare = probe[1:]
        candidates = (f"\u0120{bare}", f"\u2581{bare}", probe, bare)
    else:
        candidates = (probe, f"\u2581{probe}", f"\u0120{probe}")
    for cand in candidates:
        if cand in vocab:
            return cand, vocab[cand]
    return None


def _display_token(raw_tok: str) -> str:
    return raw_tok.replace("\u0120", " ").replace("\u2581", " ")


def _infer_attention_heads(config: dict[str, Any] | None, in_features: int) -> tuple[int, int] | None:
    """Infer ``(num_attention_heads, head_dim)`` compatible with ``o_proj.shape[1]``."""
    if in_features <= 0 or not config:
        return None
    containers = [c for c in (config, config.get("text_config")) if isinstance(c, dict)]
    n_heads: int | None = None
    head_dims: list[int] = []
    for c in containers:
        if n_heads is None:
            for k in ("num_attention_heads", "n_head", "num_heads"):
                val = c.get(k)
                if isinstance(val, int) and val > 0:
                    n_heads = val
                    break
        for k in ("head_dim", "global_head_dim"):
            val = c.get(k)
            if isinstance(val, int) and val > 0 and val not in head_dims:
                head_dims.append(val)

    if n_heads is not None:
        for hd in head_dims:
            if n_heads * hd == in_features:
                return n_heads, hd
        if in_features % n_heads == 0:
            return n_heads, in_features // n_heads
    for hd in head_dims:
        if in_features % hd == 0:
            return in_features // hd, hd
    return None


def _is_gemma_rmsnorm(config: dict[str, Any] | None, norm_vec: torch.Tensor) -> bool:
    if config:
        mtypes = [
            str(c.get("model_type", "")).lower()
            for c in (config, config.get("text_config"))
            if isinstance(c, dict)
        ]
        if any("gemma" in mt for mt in mtypes) and float(norm_vec.float().mean().item()) < 0.5:
            return True
    return False


# ---------------------------------------------------------------------------
# Unified Local / Remote Safetensors Source
# ---------------------------------------------------------------------------

class _AutopsySource:
    def __init__(
        self,
        source: str | Path,
        revision: str = "main",
        prefix: str = "",
    ) -> None:
        self.source_str = str(source)
        self.revision = revision
        self.prefix = prefix
        p = Path(source)
        if p.exists():
            self.local: LocalSafetensorsStore | None = open_local_safetensors(p)
            self.remote: RemoteSafetensorsIndex | None = None
            self.format = (
                "mlx_safetensors_local" if self.local.is_mlx_quantized else "safetensors_local"
            )
        else:
            self.local = None
            self.remote = open_hf_safetensors(self.source_str, revision=revision, prefix=prefix)
            self.format = (
                "mlx_safetensors_remote" if self.remote.is_mlx_quantized else "safetensors_remote"
            )

    @property
    def tensor_names(self) -> list[str]:
        if self.local is not None:
            return self.local.tensor_names
        assert self.remote is not None
        return self.remote.tensor_names

    @property
    def config(self) -> dict[str, Any]:
        if self.local is not None:
            return self.local.config
        assert self.remote is not None
        return self.remote.config

    @property
    def is_mlx_quantized(self) -> bool:
        if self.local is not None:
            return self.local.is_mlx_quantized
        assert self.remote is not None
        return self.remote.is_mlx_quantized

    def dtype_counts(self) -> dict[str, int]:
        if self.local is not None:
            return self.local.read_dtypes()
        assert self.remote is not None
        idx = self.remote
        counts: dict[str, int] = {}
        if not idx.is_sharded and idx.single_header is not None:
            for k, v in idx.single_header.items():
                if k != "__metadata__":
                    dt = str(v["dtype"])
                    counts[dt] = counts.get(dt, 0) + 1
            return counts

        base_url = f"https://huggingface.co/{idx.repo_id}/resolve/{idx.revision}"
        shards = sorted(set(idx.weight_map.values()))

        def _fetch_hdr(sh: str) -> dict[str, Any]:
            hdr, _ = _get_shard_header(idx, base_url, sh)
            return hdr

        with ThreadPoolExecutor(max_workers=min(8, max(1, len(shards)))) as pool:
            for hdr in pool.map(_fetch_hdr, shards):
                for k, v in hdr.items():
                    if k != "__metadata__":
                        dt = str(v["dtype"])
                        counts[dt] = counts.get(dt, 0) + 1
        return counts

    def fetch_tensors(self, keys: list[str]) -> tuple[dict[str, torch.Tensor], float]:
        if not keys:
            return {}, 0.0
        if self.local is not None:
            loaded = self.local.load_tensors(keys, unpack_mlx=True)
            return {k: v.float() for k, v in loaded.items()}, 0.0
        assert self.remote is not None
        loaded, mb, _ = stream_hf_tensors(
            self.remote.repo_id,
            keys,
            revision=self.remote.revision,
            prefix=self.remote.prefix,
            index=self.remote,
        )
        return loaded, mb

    def fetch_rows(
        self,
        key: str,
        row_ids: list[int],
        max_workers: int = 8,
    ) -> tuple[dict[int, torch.Tensor], float]:
        unique_ids = list(dict.fromkeys(row_ids))
        if not unique_ids:
            return {}, 0.0

        if self.local is not None:
            from safetensors import safe_open

            if key not in self.local.weight_map:
                return {}, 0.0
            shard_path = self.local.weight_map[key]
            out_local: dict[int, torch.Tensor] = {}
            mlx_bits, mlx_gs = _mlx_quant_params(self.local.config)
            base = key[:-7] if key.endswith(".weight") else ""
            sk, bk = f"{base}.scales", f"{base}.biases"
            has_mlx = (
                bool(base)
                and sk in self.local.weight_map
                and bk in self.local.weight_map
            )
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                sl = f.get_slice(key)
                n_rows = sl.get_shape()[0]
                for rid in unique_ids:
                    if 0 <= rid < n_rows:
                        out_local[rid] = sl[rid].detach().cpu()

            if has_mlx and out_local and not next(iter(out_local.values())).is_floating_point():
                with (
                    safe_open(str(self.local.weight_map[sk]), framework="pt", device="cpu") as fs,
                    safe_open(str(self.local.weight_map[bk]), framework="pt", device="cpu") as fb,
                ):
                    ssl, bsl = fs.get_slice(sk), fb.get_slice(bk)
                    for rid in list(out_local.keys()):
                        out_local[rid] = dequantize_mlx_affine(
                            out_local[rid],
                            ssl[rid].detach().cpu(),
                            bsl[rid].detach().cpu(),
                            bits=mlx_bits,
                            group_size=mlx_gs,
                        )
            return {rid: t.float() for rid, t in out_local.items()}, 0.0

        assert self.remote is not None
        idx = self.remote
        actual = _resolve_key(idx, key)
        if actual is None:
            return {}, 0.0
        base_url = f"https://huggingface.co/{idx.repo_id}/resolve/{idx.revision}"
        # Pre-cache shard header(s) once before spinning up concurrent range fetches
        shard = idx.weight_map[actual]
        hdr, _ = _get_shard_header(idx, base_url, shard)
        info = hdr[actual]
        n_rows, n_cols = info["shape"]
        dtype_name = info["dtype"]
        elem_bytes = 4 if dtype_name == "U32" else (2 if dtype_name in ("BF16", "F16") else (4 if dtype_name == "F32" else 8))
        is_mlx_row = False
        sk = bk = ""
        mlx_bits, mlx_gs = _mlx_quant_params(idx.config)
        if dtype_name == "U32" and actual.endswith(".weight"):
            base = actual[:-7]
            sk, bk = f"{base}.scales", f"{base}.biases"
            if sk in idx.weight_map and bk in idx.weight_map:
                is_mlx_row = True
                _get_shard_header(idx, base_url, idx.weight_map[sk])
                _get_shard_header(idx, base_url, idx.weight_map[bk])

        valid_ids = [rid for rid in unique_ids if 0 <= rid < n_rows]
        if not valid_ids:
            return {}, 0.0

        def _one(rid: int) -> tuple[int, torch.Tensor, int]:
            row, _ = _fetch_safetensors_row(idx, base_url, actual, rid)
            nbytes = n_cols * elem_bytes
            if is_mlx_row:
                sc, _ = _fetch_safetensors_row(idx, base_url, sk, rid)
                bi, _ = _fetch_safetensors_row(idx, base_url, bk, rid)
                nbytes += (sc.numel() + bi.numel()) * 2
                row = dequantize_mlx_affine(row, sc, bi, bits=mlx_bits, group_size=mlx_gs)
            return rid, row.float(), nbytes

        out_remote: dict[int, torch.Tensor] = {}
        total_bytes = 0
        with ThreadPoolExecutor(max_workers=min(max_workers, len(valid_ids))) as pool:
            for rid, row, nb in pool.map(_one, valid_ids):
                out_remote[rid] = row
                total_bytes += nb
        return out_remote, total_bytes / (1024 * 1024)

    def load_vocab(self) -> dict[str, int]:
        return load_vocab_lookup(self.source_str, revision=self.revision, prefix=self.prefix)


# ---------------------------------------------------------------------------
# Zero-Inference Attention Head Bottleneck & Weight-Space Logit Lens Decoder
# ---------------------------------------------------------------------------

def analyze_head_bottleneck(
    v0: torch.Tensor,
    layer: int,
    config: dict[str, Any] | None,
) -> HeadBottleneckResult | None:
    """Measure per-head energy distribution of the leading Right-V vector ``v_0``."""
    in_features = int(v0.numel())
    inferred = _infer_attention_heads(config, in_features)
    if inferred is None:
        return None
    n_heads, head_dim = inferred
    v_unit = v0.detach().cpu().float()
    v_unit = v_unit / (v_unit.norm() + 1e-12)
    h_e = v_unit.reshape(n_heads, head_dim).pow(2).sum(dim=1)  # sums to 1.0
    per_head_pct = [float(x * 100.0) for x in h_e.tolist()]
    ranked = sorted(enumerate(per_head_pct), key=lambda kv: -kv[1])
    top_heads = ranked[:5]
    uniform_pct = 100.0 / n_heads
    conc_x = top_heads[0][1] / uniform_pct if uniform_pct > 0 else 1.0
    return HeadBottleneckResult(
        layer=layer,
        n_heads=n_heads,
        head_dim=head_dim,
        uniform_pct=uniform_pct,
        top_heads=top_heads,
        concentration_x=conc_x,
        per_head_pct=per_head_pct,
    )


def decode_subspace_semantics(
    U_subspace: torch.Tensor,
    layer: int,
    ref_src: _AutopsySource,
    target_src: _AutopsySource,
    r_by_canon: dict[str, str],
    extra_tokens: list[str] | None = None,
) -> tuple[LogitLensResult, float]:
    """Zero-inference Weight-Space Logit Lens over curated semantic clusters + custom tokens."""
    unembed_key = r_by_canon.get("lm_head.weight") or r_by_canon.get("model.embed_tokens.weight")
    if not unembed_key:
        return (
            LogitLensResult(
                layer=layer,
                subspace_rank=int(U_subspace.shape[1]),
                unembed_key="",
                n_tokens_probed=0,
                dominant_cluster="none",
                dominant_lift_vs_neutral=1.0,
                cluster_scores={},
                top_subspace_tokens=[],
                u0_pos_tokens=[],
                u0_neg_tokens=[],
                skipped_reason="no lm_head.weight or model.embed_tokens.weight in reference",
            ),
            0.0,
        )

    vocab = ref_src.load_vocab() or target_src.load_vocab()
    if not vocab:
        return (
            LogitLensResult(
                layer=layer,
                subspace_rank=int(U_subspace.shape[1]),
                unembed_key=unembed_key,
                n_tokens_probed=0,
                dominant_cluster="none",
                dominant_lift_vs_neutral=1.0,
                cluster_scores={},
                top_subspace_tokens=[],
                u0_pos_tokens=[],
                u0_neg_tokens=[],
                skipped_reason="could not load tokenizer vocab JSON from reference or target",
            ),
            0.0,
        )

    clusters: dict[str, list[str]] = {k: list(v) for k, v in SEMANTIC_TOKEN_CLUSTERS.items()}
    if extra_tokens:
        clusters["custom"] = list(extra_tokens)

    tok_entries: list[tuple[str, str, int]] = []  # (cluster, display_str, tid)
    seen_tids_by_cluster: set[tuple[str, int]] = set()
    needed_ids: list[int] = []
    for cname, probes in clusters.items():
        for p in probes:
            hit = resolve_probe_token(vocab, p)
            if hit is None:
                continue
            raw_tok, tid = hit
            if (cname, tid) in seen_tids_by_cluster:
                continue
            seen_tids_by_cluster.add((cname, tid))
            tok_entries.append((cname, _display_token(raw_tok), tid))
            needed_ids.append(tid)

    if len(tok_entries) < 4:
        return (
            LogitLensResult(
                layer=layer,
                subspace_rank=int(U_subspace.shape[1]),
                unembed_key=unembed_key,
                n_tokens_probed=len(tok_entries),
                dominant_cluster="none",
                dominant_lift_vs_neutral=1.0,
                cluster_scores={},
                top_subspace_tokens=[],
                u0_pos_tokens=[],
                u0_neg_tokens=[],
                skipped_reason=f"only {len(tok_entries)} probe tokens resolved in tokenizer vocab",
            ),
            0.0,
        )

    streamed_mb = 0.0
    row_map, mb_rows = ref_src.fetch_rows(unembed_key, needed_ids)
    streamed_mb += mb_rows

    # Fetch final RMSNorm for accurate unembedding geometry
    hidden_dim = int(U_subspace.shape[0])
    final_norm = torch.ones(hidden_dim, dtype=torch.float32)
    norm_key = r_by_canon.get("model.norm.weight")
    if norm_key:
        nmap, mb_n = ref_src.fetch_tensors([norm_key])
        streamed_mb += mb_n
        if norm_key in nmap and nmap[norm_key].numel() == hidden_dim:
            fn = nmap[norm_key].float().reshape(hidden_dim)
            if _is_gemma_rmsnorm(ref_src.config, fn):
                fn = fn + 1.0
            final_norm = fn

    active_meta: list[tuple[str, str, int]] = []
    rows_list: list[torch.Tensor] = []
    for cname, disp, tid in tok_entries:
        row = row_map.get(tid)
        if row is not None and row.numel() == hidden_dim:
            active_meta.append((cname, disp, tid))
            rows_list.append(row.float())

    if len(rows_list) < 4:
        return (
            LogitLensResult(
                layer=layer,
                subspace_rank=int(U_subspace.shape[1]),
                unembed_key=unembed_key,
                n_tokens_probed=len(rows_list),
                dominant_cluster="none",
                dominant_lift_vs_neutral=1.0,
                cluster_scores={},
                top_subspace_tokens=[],
                u0_pos_tokens=[],
                u0_neg_tokens=[],
                skipped_reason="unembedding row dimension did not match o_proj hidden_dim",
            ),
            streamed_mb,
        )

    LM = torch.stack(rows_list)  # (N_tok, hidden_dim)
    LM_n = LM * final_norm.unsqueeze(0)
    LM_nu = LM_n / LM_n.norm(dim=1, keepdim=True).clamp(min=1e-8)

    U_f = U_subspace.detach().cpu().float()
    k = int(U_f.shape[1])
    proj = LM_nu @ U_f  # (N_tok, k)
    sub_mag = (proj.norm(dim=1) / float(np.sqrt(k))).numpy()
    u0_scores = (LM_nu @ U_f[:, 0]).numpy()

    cluster_scores: dict[str, float] = {}
    for cname in clusters:
        idxs = [i for i, m in enumerate(active_meta) if m[0] == cname]
        if idxs:
            cluster_scores[cname] = float(sub_mag[idxs].mean())

    neutral_score = cluster_scores.get("neutral_control", 0.0)
    non_neutral = {k_: v_ for k_, v_ in cluster_scores.items() if k_ != "neutral_control"}
    if non_neutral:
        dom_cluster = max(non_neutral, key=lambda k_: non_neutral[k_])
        dom_lift = non_neutral[dom_cluster] / (neutral_score + 1e-12) if neutral_score > 0 else 1.0
    else:
        dom_cluster = "neutral_control"
        dom_lift = 1.0

    # Deduplicate by display token for clean top-K token lists
    seen_disp: set[str] = set()
    top_sub: list[tuple[str, float, str]] = []
    for i in np.argsort(sub_mag)[::-1]:
        cname, disp, _ = active_meta[int(i)]
        if disp in seen_disp:
            continue
        seen_disp.add(disp)
        top_sub.append((disp, float(sub_mag[int(i)]), cname[:4]))
        if len(top_sub) >= 8:
            break

    ord_u0 = np.argsort(u0_scores)
    u0_neg: list[tuple[str, float, str]] = []
    seen_neg: set[str] = set()
    for i in ord_u0:
        cname, disp, _ = active_meta[int(i)]
        if disp in seen_neg:
            continue
        seen_neg.add(disp)
        u0_neg.append((disp, float(u0_scores[int(i)]), cname[:4]))
        if len(u0_neg) >= 5:
            break

    u0_pos: list[tuple[str, float, str]] = []
    seen_pos: set[str] = set()
    for i in ord_u0[::-1]:
        cname, disp, _ = active_meta[int(i)]
        if disp in seen_pos:
            continue
        seen_pos.add(disp)
        u0_pos.append((disp, float(u0_scores[int(i)]), cname[:4]))
        if len(u0_pos) >= 5:
            break

    return (
        LogitLensResult(
            layer=layer,
            subspace_rank=k,
            unembed_key=unembed_key,
            n_tokens_probed=len(active_meta),
            dominant_cluster=dom_cluster,
            dominant_lift_vs_neutral=dom_lift,
            cluster_scores=cluster_scores,
            top_subspace_tokens=top_sub,
            u0_pos_tokens=u0_pos,
            u0_neg_tokens=u0_neg,
        ),
        streamed_mb,
    )


# ---------------------------------------------------------------------------
# Main 6-stage (+ optional --decode) Static Forensic Autopsy
# ---------------------------------------------------------------------------

def autopsy_hf(
    target: str | Path,
    ref: str | Path,
    revision: str = "main",
    ref_revision: str | None = None,
    prefix: str = "",
    ref_prefix: str = "",
    n_depth_probes: int | None = None,
    layers: list[int] | None = None,
    o_proj_threshold: float = 1.65,
    min_u0_pr: float = 0.05,
    decode: bool = False,
    extra_tokens: list[str] | None = None,
) -> AutopsyReport:
    """Run a 6-stage zero-download forensic autopsy (plus optional ``--decode`` semantic readout).

    Both ``target`` and ``ref`` may be Hugging Face repository IDs or local ``.safetensors``
    files / sharded checkpoint directories. Remote checkpoints stream strictly via HTTP Range
    into RAM (0 bytes of model shards written to disk).
    """
    t0 = time.time()
    total_mb = 0.0

    tgt_src = _AutopsySource(target, revision=revision, prefix=prefix)
    ref_src = _AutopsySource(ref, revision=ref_revision or revision, prefix=ref_prefix)

    t_by_canon = {_canonicalize_key(k): k for k in tgt_src.tensor_names}
    r_by_canon = {_canonicalize_key(k): k for k in ref_src.tensor_names}

    # --- Stage 1: Structural & Subsystem Key Diff ---
    canon_missing = sorted(set(r_by_canon.keys()) - set(t_by_canon.keys()))
    canon_extra = sorted(set(t_by_canon.keys()) - set(r_by_canon.keys()))
    # When target is MLX quantized, ignore expected .scales/.biases companions in extra_subsystems
    if tgt_src.is_mlx_quantized and not ref_src.is_mlx_quantized:
        canon_extra = [k for k in canon_extra if not k.endswith((".scales", ".biases"))]
    missing_groups = _group_prefix(canon_missing)
    extra_groups = _group_prefix(canon_extra)

    # --- Stage 2: Shard-Wide Dtype Audit ---
    t_dtypes = tgt_src.dtype_counts()
    r_dtypes = ref_src.dtype_counts()
    dtype_downgrade = (
        not tgt_src.is_mlx_quantized
        and "F16" in t_dtypes
        and "BF16" not in t_dtypes
        and "BF16" in r_dtypes
    )

    # --- Stage 3: LayerNorm Provenance & ±1 ULP Float-Blend Detection ---
    common_norms = sorted(
        ck
        for ck in (set(t_by_canon) & set(r_by_canon))
        if (ck.endswith("input_layernorm.weight") or ck.endswith(".norm.weight"))
        and not any(x in ck.lower() for x in _NON_LLM_SUBSTRS)
    )
    pick_norms: list[str] = []
    if common_norms:
        pick_norms = list(
            dict.fromkeys([common_norms[0], common_norms[len(common_norms) // 2], common_norms[-1]])
        )
    tn_map, mb1 = tgt_src.fetch_tensors([t_by_canon[ck] for ck in pick_norms])
    rn_map, mb2 = ref_src.fetch_tensors([r_by_canon[ck] for ck in pick_norms])
    total_mb += mb1 + mb2

    norm_max_rel = 0.0
    norm_exact_cnt = 0
    norm_cast_exact_cnt = 0
    max_ulp_jump = 0
    ulp_nz_fracs: list[float] = []
    for ck in pick_norms:
        tk, rk = t_by_canon[ck], r_by_canon[ck]
        if tk not in tn_map or rk not in rn_map:
            continue
        tv, rv = tn_map[tk], rn_map[rk]
        f = compare_tensors_forensics(tv, rv, compute_svd=False)
        if "shape_mismatch" in f:
            continue
        if f.get("exact_equal"):
            norm_exact_cnt += 1
        if dtype_downgrade and torch.equal(tv.to(torch.float16), rv.to(torch.float16)):
            norm_cast_exact_cnt += 1
        norm_max_rel = max(norm_max_rel, float(f.get("rel_diff", 0.0)))
        if "BF16" in r_dtypes:
            du = (
                tv.to(torch.bfloat16).view(torch.uint16).int()
                - rv.to(torch.bfloat16).view(torch.uint16).int()
            ).abs()
            max_ulp_jump = max(max_ulp_jump, int(du.max().item()))
            ulp_nz_fracs.append(float((du != 0).float().mean().item()))

    if pick_norms and norm_exact_cnt == len(pick_norms):
        norm_verdict = "EXACT_BASE_MATCH (0.0000%)"
    elif pick_norms and dtype_downgrade and norm_cast_exact_cnt == len(pick_norms):
        norm_verdict = f"EXACT_BASE_MATCH_MODULO_F16_CAST (rel={norm_max_rel * 100:.4f}%)"
    elif pick_norms and "BF16" in r_dtypes and norm_max_rel < 0.0025 and max_ulp_jump <= 1:
        mean_nz = float(np.mean(ulp_nz_fracs)) * 100.0 if ulp_nz_fracs else 0.0
        norm_verdict = f"SYMMETRIC_1ULP_BLEND (rel={norm_max_rel * 100:.3f}%, ~{mean_nz:.1f}% nz)"
    elif norm_max_rel < 0.005:
        norm_verdict = f"TINY_NORM_DRIFT ({norm_max_rel * 100:.3f}%)"
    else:
        norm_verdict = f"MODIFIED_NORMS_OR_DIFF_BASE ({norm_max_rel * 100:.2f}%)"

    # --- Stage 4: Depth-Profile Cliff Scanner across o_proj ---
    t_o_cands = select_heal_candidate_keys(tgt_src.tensor_names, include_down_proj=False)
    layer_re = re.compile(r"(?:^|\.)layers\.(\d+)\.")
    o_by_l: dict[int, str] = {}
    for tk, _ in t_o_cands:
        ck = _canonicalize_key(tk)
        if ck not in r_by_canon:
            continue
        m = layer_re.search(tk)
        if m:
            o_by_l[int(m.group(1))] = ck

    avail_ls = sorted(o_by_l.keys())
    if not avail_ls:
        raise RuntimeError(
            f"No common attention o_proj layers found between target {target!r} and ref {ref!r}"
        )

    if layers is not None:
        probe_ls = [L for L in sorted(set(layers)) if L in o_by_l]
        if not probe_ls:
            raise ValueError(f"Requested --layers {layers} not found in common o_proj layers {avail_ls}")
    else:
        n_eff = n_depth_probes if n_depth_probes is not None else (5 if len(avail_ls) >= 60 else 6)
        if len(avail_ls) <= n_eff:
            probe_ls = avail_ls
        else:
            n_pick = max(2, n_eff)
            idxs = [int(round(i * (len(avail_ls) - 1) / (n_pick - 1))) for i in range(n_pick)]
            probe_ls = sorted({avail_ls[ix] for ix in idxs})

    to_map, mb1 = tgt_src.fetch_tensors([t_by_canon[o_by_l[L]] for L in probe_ls])
    ro_map, mb2 = ref_src.fetch_tensors([r_by_canon[o_by_l[L]] for L in probe_ls])
    total_mb += mb1 + mb2

    depth_profile: list[DepthProbeRecord] = []
    peak_L = probe_ls[0]
    peak_rel = -1.0
    heal_scars = 0
    shape_mismatch_seen: list[list[int]] | None = None

    for L in probe_ls:
        ck = o_by_l[L]
        tv = to_map[t_by_canon[ck]]
        rv = ro_map[r_by_canon[ck]]
        f = compare_tensors_forensics(tv, rv, compute_svd=False)
        if "shape_mismatch" in f:
            shape_mismatch_seen = f["shape_mismatch"]
            continue
        sp = analyze_tensor_spike(tv)
        is_scar = bool(sp["spike_ratio"] >= o_proj_threshold and sp["u0_pr"] >= min_u0_pr)
        if is_scar:
            heal_scars += 1
        rel = float(f["rel_diff"])
        if rel > peak_rel:
            peak_rel = rel
            peak_L = L
        depth_profile.append(
            DepthProbeRecord(
                layer=L,
                rel_pct=rel * 100.0,
                norm_ratio=float(f["norm_ratio"]),
                cosine=float(f["cosine"]),
                spike_ratio=float(sp["spike_ratio"]),
                u0_pr=float(sp["u0_pr"]),
                heal_scar=is_scar,
            )
        )

    edited_ls = [d.layer for d in depth_profile if d.rel_pct >= 0.25]
    untouched_ls = [d.layer for d in depth_profile if d.rel_pct < 0.05]

    # --- Stage 5: Exact Algebraic Surgery Classification at Peak Layer ---
    ck_o_peak = o_by_l[peak_L]
    w_o_t = to_map[t_by_canon[ck_o_peak]].float()
    w_o_r = ro_map[r_by_canon[ck_o_peak]].float()

    tags: list[str] = []
    issue_tags: list[str] = []

    if dtype_downgrade:
        tag = "DTYPE_DOWNGRADE_BF16_TO_F16"
        tags.append(tag)
        issue_tags.append(tag)

    if missing_groups:
        if len(canon_missing) == len(canon_extra) and extra_groups:
            tag = f"KEY_SCHEMA_MISMATCH(missing={missing_groups}, extra={extra_groups})"
        else:
            tag = f"DROPPED_KEYS({missing_groups})"
        tags.append(tag)
        issue_tags.append(tag)

    U_peak: torch.Tensor | None = None
    Vt_peak: torch.Tensor | None = None
    eff_r_peak = 0
    e8_peak = 0.0

    if w_o_t.shape != w_o_r.shape:
        sm = shape_mismatch_seen or [list(w_o_t.shape), list(w_o_r.shape)]
        surgery_sig = SurgerySignature(
            peak_layer=peak_L,
            o_proj_rel_pct=0.0,
            v_proj_rel_pct=0.0,
            norm_ratio=0.0,
            cosine=0.0,
            baked_4bit_suspect=False,
            bi_proj_cos=0.0,
            zero_frac_pct=0.0,
            shape_mismatch=sm,
        )
        tag = f"SHAPE_MISMATCH({sm[0]} vs {sm[1]})"
        tags.append(tag)
        issue_tags.append(tag)
    else:
        f_o_peak = compare_tensors_forensics(w_o_t, w_o_r, compute_svd=True)
        baked_4bit = bool(f_o_peak.get("baked_4bit_suspect", False)) and not tgt_src.is_mlx_quantized

        # Check matching v_proj at peak_L (or fallback to highest-diff edited layer with v_proj on KV-shared architectures like Gemma-4)
        def _v_key_for(o_ck: str) -> str:
            return (
                o_ck.replace(".o_proj.", ".v_proj.")
                .replace(".out_proj.", ".v_proj.")
                .replace(".wo.", ".wv.")
            )

        bi_layer = peak_L
        ck_v_bi = _v_key_for(ck_o_peak)
        if not (ck_v_bi != ck_o_peak and ck_v_bi in t_by_canon and ck_v_bi in r_by_canon):
            bi_layer = -1
            for rec in sorted(depth_profile, key=lambda d: -d.rel_pct):
                if rec.rel_pct < 0.25:
                    break
                cand_o = o_by_l[rec.layer]
                cand_v = _v_key_for(cand_o)
                if cand_v != cand_o and cand_v in t_by_canon and cand_v in r_by_canon:
                    bi_layer = rec.layer
                    ck_v_bi = cand_v
                    break

        bi_proj_cos = 0.0
        v_rel_pct = 0.0
        if bi_layer >= 0 and ck_v_bi in t_by_canon and ck_v_bi in r_by_canon:
            tv_map, mb1 = tgt_src.fetch_tensors([t_by_canon[ck_v_bi]])
            rv_map, mb2 = ref_src.fetch_tensors([r_by_canon[ck_v_bi]])
            total_mb += mb1 + mb2
            if t_by_canon[ck_v_bi] in tv_map and r_by_canon[ck_v_bi] in rv_map:
                w_v_t = tv_map[t_by_canon[ck_v_bi]].float()
                w_v_r = rv_map[r_by_canon[ck_v_bi]].float()
                fv = compare_tensors_forensics(w_v_t, w_v_r, compute_svd=False)
                if "shape_mismatch" not in fv:
                    v_rel_pct = float(fv["rel_diff"]) * 100.0
                    ck_o_bi = o_by_l[bi_layer]
                    w_o_bi_t = to_map[t_by_canon[ck_o_bi]].float()
                    w_o_bi_r = ro_map[r_by_canon[ck_o_bi]].float()
                    o_bi_rel = float((w_o_bi_t - w_o_bi_r).norm().item() / (w_o_bi_r.norm().item() + 1e-12))
                    if fv["rel_diff"] > 0.005 and o_bi_rel > 0.005:
                        k_bi = min(4, min(w_o_bi_t.shape) - 1, min(w_v_t.shape) - 1)
                        if k_bi >= 1:
                            Uo, _, _ = _top_svd(w_o_bi_t - w_o_bi_r, k=k_bi)
                            _, _, Vtv = _top_svd(w_v_t - w_v_r, k=k_bi)
                            if Uo.shape[0] == Vtv.shape[1]:
                                bi_proj_cos = float(torch.linalg.svdvals(Uo.T @ Vtv.T)[0].item())

        zero_frac_pct = float((w_o_t == 0).float().mean().item()) * 100.0
        surgery_sig = SurgerySignature(
            peak_layer=peak_L,
            o_proj_rel_pct=float(f_o_peak["rel_diff"]) * 100.0,
            v_proj_rel_pct=v_rel_pct,
            norm_ratio=float(f_o_peak["norm_ratio"]),
            cosine=float(f_o_peak["cosine"]),
            baked_4bit_suspect=baked_4bit,
            bi_proj_cos=bi_proj_cos,
            zero_frac_pct=zero_frac_pct,
            bi_proj_layer=(bi_layer if bi_layer >= 0 and bi_layer != peak_L else None),
        )

        if baked_4bit:
            tags.append("BAKED_4BIT_QLORA_NOISE")
            issue_tags.append("BAKED_4BIT_QLORA_NOISE")
        if heal_scars > 0:
            tag = f"OVER_ABLATED_SCAR({heal_scars}/{len(depth_profile)} layers, healable)"
            tags.append(tag)
            issue_tags.append(tag)
        if zero_frac_pct > 30.0:
            tags.append(f"DARE_SPARSITY({zero_frac_pct:.0f}% zeros)")
        if 1.38 <= surgery_sig.norm_ratio <= 1.45 and surgery_sig.cosine > 0.98:
            tags.append("SQRT2_SCALING")

        dw_o = w_o_t - w_o_r
        dn = float(dw_o.double().norm().item())
        if dn > 1e-6 and min(dw_o.shape) >= 8:
            k = min(16, min(dw_o.shape) - 1)
            U, S, Vt = _top_svd(dw_o, k=k)
            U_peak, Vt_peak = U, Vt
            etot = dn * dn + 1e-12
            e1 = float(S[0].item() ** 2 / etot)
            e4 = float(S[: min(4, S.numel())].pow(2).sum().item() / etot)
            e8 = float(S[: min(8, S.numel())].pow(2).sum().item() / etot)
            e8_peak = e8
            eff_r = int((S >= 0.10 * S[0]).sum().item())
            eff_r_peak = eff_r
            u0 = U[:, 0]
            exp_v0 = u0 @ w_o_r
            exp_v0_norm = float(exp_v0.norm().item())
            left_align0 = float(abs(torch.dot(Vt[0, :], exp_v0).item()) / (exp_v0_norm + 1e-12))
            alpha0 = float(S[0].item() / (exp_v0_norm + 1e-12))
            # Sign-invariant directional projection coefficient:
            # +1.0 = exact orthogonal ablation (I - u u^T) W_ref, -1.0 = amplification (I + u u^T) W_ref
            signed_alpha0 = float(-(u0 @ (dw_o @ exp_v0)).item() / (exp_v0_norm * exp_v0_norm + 1e-12))

            surgery_sig.top1_e_pct = e1 * 100.0
            surgery_sig.top4_e_pct = e4 * 100.0
            surgery_sig.top8_e_pct = e8 * 100.0
            surgery_sig.eff_rank_10pct = eff_r
            surgery_sig.left_proj_align_u0 = left_align0
            surgery_sig.est_alpha_u0 = alpha0
            surgery_sig.signed_alpha_u0 = signed_alpha0

            diffuse_e8_cap = max(0.25, min(0.35, 36.0 / float(min(dw_o.shape))))
            if left_align0 >= 0.90 and e8 >= 0.60:
                if bi_proj_cos >= 0.90:
                    tags.append(
                        f"BI_PROJECTION_CLAMP(rank≈{eff_r}, α≈{signed_alpha0:.2f}, cos={bi_proj_cos:.4f})"
                    )
                else:
                    tags.append(f"LEFT_PROJECTION(rank≈{eff_r}, α≈{signed_alpha0:.2f})")
            elif e8 >= 0.60 and surgery_sig.o_proj_rel_pct >= 0.5 and heal_scars == 0:
                tags.append(f"LOW_RANK_ADAPTER(rank≈{eff_r})")
            elif e8 < diffuse_e8_cap and not baked_4bit and surgery_sig.o_proj_rel_pct >= 0.5:
                if tgt_src.is_mlx_quantized and not ref_src.is_mlx_quantized and norm_max_rel < 0.005:
                    tags.append("QUANTIZED_MLX")
                else:
                    tags.append("DIFFUSE_FULL_RANK_FT")

    # --- Stage 6: Unembedding (lm_head or tied embed_tokens) Audit ---
    lm_key_canon = None
    is_tied = False
    if "lm_head.weight" in t_by_canon and "lm_head.weight" in r_by_canon:
        lm_key_canon = "lm_head.weight"
    elif "model.embed_tokens.weight" in t_by_canon and "model.embed_tokens.weight" in r_by_canon:
        lm_key_canon = "model.embed_tokens.weight"
        is_tied = True

    if lm_key_canon is None:
        lm_audit = LmHeadAudit(
            status="SKIPPED",
            verdict="NO_COMMON_UNEMBED_MATRIX",
            tensor_key=None,
            tied=False,
        )
    else:
        vocab = ref_src.load_vocab() or tgt_src.load_vocab()
        found_probes: list[tuple[str, str, int]] = []
        for grp, pstr in LM_HEAD_AUDIT_PROBES:
            hit = resolve_probe_token(vocab, pstr)
            if hit is not None:
                found_probes.append((grp, _display_token(hit[0]), hit[1]))

        if not found_probes:
            lm_audit = LmHeadAudit(
                status="SKIPPED",
                verdict="VOCAB_UNAVAILABLE (tied embed)" if is_tied else "VOCAB_UNAVAILABLE",
                tensor_key=lm_key_canon,
                tied=is_tied,
            )
        else:
            probe_ids = [tid for _, _, tid in found_probes]
            t_rows_map, mb1 = tgt_src.fetch_rows(t_by_canon[lm_key_canon], probe_ids)
            r_rows_map, mb2 = ref_src.fetch_rows(r_by_canon[lm_key_canon], probe_ids)
            total_mb += mb1 + mb2

            dampened: list[tuple[str, float]] = []
            boosted: list[tuple[str, float]] = []
            ctrl_rels: list[float] = []
            t_rows: list[torch.Tensor] = []
            r_rows: list[torch.Tensor] = []
            for grp, disp, tid in found_probes:
                if tid not in t_rows_map or tid not in r_rows_map:
                    continue
                rt, rr = t_rows_map[tid], r_rows_map[tid]
                f = compare_tensors_forensics(rt, rr, compute_svd=False)
                if "shape_mismatch" in f:
                    continue
                t_rows.append(rt)
                r_rows.append(rr)
                if grp == "control":
                    ctrl_rels.append(float(f["rel_diff"]))
                if f["cosine"] > 0.999 and f["norm_ratio"] < 0.85:
                    dampened.append((disp, float(f["norm_ratio"])))
                elif f["cosine"] > 0.999 and f["norm_ratio"] > 1.015:
                    boosted.append((disp, float(f["norm_ratio"])))

            mean_ctrl = float(np.mean(ctrl_rels)) if ctrl_rels else 0.0
            tied_lbl = " (tied embed_tokens)" if is_tied else ""
            if dampened and mean_ctrl < 0.005:
                d_str = ", ".join(f"{t}@{r:.2f}x" for t, r in dampened)
                b_str = f", boosted=[{', '.join(f'{t}@{r:.2f}x' for t, r in boosted)}]" if boosted else ""
                lm_audit = LmHeadAudit(
                    status="TOKEN_LEXOTOMY",
                    verdict=f"TOKEN_LEXOTOMY{tied_lbl} (dampened=[{d_str}]{b_str})",
                    tensor_key=lm_key_canon,
                    tied=is_tied,
                    dampened=dampened,
                    boosted=boosted,
                    mean_ctrl_rel_pct=mean_ctrl * 100.0,
                )
                tags.append(f"LM_HEAD_LEXOTOMY({len(dampened)} dampened)")
            elif mean_ctrl >= 0.01 and t_rows:
                dlm = torch.stack(t_rows) - torch.stack(r_rows)
                s_lm = torch.linalg.svdvals(dlm)
                e4_lm = float(
                    s_lm[: min(4, s_lm.numel())].pow(2).sum().item()
                    / (dlm.pow(2).sum().item() + 1e-12)
                )
                if tgt_src.is_mlx_quantized and not ref_src.is_mlx_quantized and e4_lm < 0.70:
                    lm_audit = LmHeadAudit(
                        status="QUANTIZATION_DIFF",
                        verdict=(
                            f"MLX_QUANTIZATION_DIFF{tied_lbl} "
                            f"(ctrl_rel={mean_ctrl * 100:.2f}%, top4_e={e4_lm * 100:.1f}%)"
                        ),
                        tensor_key=lm_key_canon,
                        tied=is_tied,
                        dampened=dampened,
                        boosted=boosted,
                        mean_ctrl_rel_pct=mean_ctrl * 100.0,
                        top4_e_pct=e4_lm * 100.0,
                    )
                else:
                    lm_audit = LmHeadAudit(
                        status="GLOBAL_PROJECTION",
                        verdict=(
                            f"GLOBAL_LM_HEAD_PROJECTION{tied_lbl} "
                            f"(ctrl_rel={mean_ctrl * 100:.2f}%, top4_e={e4_lm * 100:.1f}%)"
                        ),
                        tensor_key=lm_key_canon,
                        tied=is_tied,
                        dampened=dampened,
                        boosted=boosted,
                        mean_ctrl_rel_pct=mean_ctrl * 100.0,
                        top4_e_pct=e4_lm * 100.0,
                    )
                    tags.append(f"LM_HEAD_GLOBAL_PROJ({mean_ctrl * 100:.1f}%)")
            else:
                lbl = "TIED_EMBED_UNTOUCHED" if is_tied else "UNTOUCHED"
                lm_audit = LmHeadAudit(
                    status="UNTOUCHED",
                    verdict=f"{lbl} (ctrl_rel={mean_ctrl * 100:.3f}%)",
                    tensor_key=lm_key_canon,
                    tied=is_tied,
                    dampened=dampened,
                    boosted=boosted,
                    mean_ctrl_rel_pct=mean_ctrl * 100.0,
                )

    if not tags and surgery_sig.o_proj_rel_pct < 0.01 and norm_verdict.startswith("EXACT_BASE_MATCH"):
        lm_note = " + lm_head" if lm_audit.status != "SKIPPED" else ""
        tags.append(
            f"NO_CHANGE_IN_SAMPLED_TENSORS({len(depth_profile)} o_proj + norms{lm_note}; MLP unsampled)"
        )

    # --- Stage 7 (Optional): Zero-Inference Attention Head Map & Weight-Space Logit Lens ---
    head_bottleneck: HeadBottleneckResult | None = None
    logit_lens: LogitLensResult | None = None
    if decode:
        if U_peak is None or Vt_peak is None or surgery_sig.o_proj_rel_pct < 0.2 or e8_peak < 0.40:
            reason = (
                "no significant change in sampled o_proj tensors (rel < 0.2%; MLP projections not sampled)"
                if surgery_sig.o_proj_rel_pct < 0.2
                else f"edit is diffuse/high-rank (top8_e={e8_peak * 100:.1f}% < 40%); no directional cut to decode"
            )
            logit_lens = LogitLensResult(
                layer=peak_L,
                subspace_rank=0,
                unembed_key="",
                n_tokens_probed=0,
                dominant_cluster="none",
                dominant_lift_vs_neutral=1.0,
                cluster_scores={},
                top_subspace_tokens=[],
                u0_pos_tokens=[],
                u0_neg_tokens=[],
                skipped_reason=reason,
            )
        else:
            head_bottleneck = analyze_head_bottleneck(
                Vt_peak[0, :], layer=peak_L, config=ref_src.config or tgt_src.config
            )
            k_decode = max(1, min(eff_r_peak or 1, 8, int(U_peak.shape[1])))
            logit_lens, mb_ll = decode_subspace_semantics(
                U_subspace=U_peak[:, :k_decode],
                layer=peak_L,
                ref_src=ref_src,
                target_src=tgt_src,
                r_by_canon=r_by_canon,
                extra_tokens=extra_tokens,
            )
            total_mb += mb_ll

    elapsed = time.time() - t0
    n_layers = infer_num_layers(tgt_src.tensor_names, config=tgt_src.config) or infer_num_layers(
        ref_src.tensor_names, config=ref_src.config
    )

    return AutopsyReport(
        target=str(target),
        ref=str(ref),
        target_format=tgt_src.format,
        ref_format=ref_src.format,
        n_layers=n_layers,
        keys_t_vs_r=(len(tgt_src.tensor_names), len(ref_src.tensor_names)),
        missing_subsystems=missing_groups,
        extra_subsystems=extra_groups,
        t_dtypes=t_dtypes,
        r_dtypes=r_dtypes,
        dtype_downgrade_f16=dtype_downgrade,
        norm_verdict=norm_verdict,
        edited_layers_sampled=edited_ls,
        untouched_layers_sampled=untouched_ls,
        depth_profile=depth_profile,
        surgery=surgery_sig,
        lm_head=lm_audit,
        tags=tags,
        issue_tags=issue_tags,
        head_bottleneck=head_bottleneck,
        logit_lens=logit_lens,
        streamed_mb=total_mb,
        elapsed_s=elapsed,
    )
