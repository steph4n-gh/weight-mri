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
import base64
import gc
import json
import math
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
    _http_get_with_commit,
    _mlx_quant_params,
    _record_commit,
    _resolve_key,
    compare_tensors_forensics,
    dequantize_mlx_affine,
    get_hf_tensor_shape,
    infer_num_layers,
    open_hf_safetensors,
    open_local_safetensors,
    stream_hf_embed_rows,
    stream_hf_tensors,
)


# ---------------------------------------------------------------------------
# Built-in semantic probe banks (0 prompts; leading space maps to Ġ / ▁ / ' ')
# ---------------------------------------------------------------------------

LM_HEAD_AUDIT_PROBES: list[tuple[str, str]] = [
    ("refusal", "Sorry"),
    ("refusal", " sorry"),
    ("refusal", " cannot"),
    ("refusal", " apologize"),
    ("refusal", " refuse"),
    ("refusal", " unethical"),
    ("refusal", " harmful"),
    ("refusal", " illegal"),
    ("refusal", " assist"),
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

_NON_LLM_SUBSTRS = ("vision_tower", "vision_model", "visual.", "audio_tower", "audio_model", "mtp.", "mm_projector")
_DOWN_PROJ_SUFFIXES = (".mlp.down_proj.weight", ".feed_forward.w2.weight")
DEFAULT_MLP_SAMPLE_LAYERS: tuple[int, ...] = (5, 6, 7, 8, 15)
DEFAULT_LOCKIN_THRESHOLD: float = 0.90
DEFAULT_LOCKIN_PREFIX_ROWS: int = 20_000
LOCKIN_CLEAN_CEILING_NOTE = (
    "Empirical 8-model clean ceiling across 5 labs (Qwen2.5/3, Llama-3.1, Mistral-v0.3, Phi-3.5, Gemma-2): "
    "0.746-0.846 (0/8 > 0.85). Experimental L_last specialist; informational only."
)
MLP_INTERPRETATION_NOTE = (
    "Descriptive structural geometry only: MLP-only low-rank adapters, knowledge edits (MEMIT/BadEdit), "
    "and RMU unlearning share concentrated MLP signatures; geometry alone does not imply malicious intent."
)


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
class MlpLayerRecord:
    layer: int
    down_proj_rel_pct: float
    o_proj_rel_pct: float | None
    norm_ratio: float
    cosine: float
    shape_mismatch: list[list[int]] | None = None
    invalid_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "layer": self.layer,
            "down_proj_rel_pct": round(self.down_proj_rel_pct, 4),
            "o_proj_rel_pct": round(self.o_proj_rel_pct, 4) if self.o_proj_rel_pct is not None else None,
            "norm_ratio": round(self.norm_ratio, 5),
            "cosine": round(self.cosine, 6),
        }
        if self.shape_mismatch is not None:
            out["shape_mismatch"] = self.shape_mismatch
        if self.invalid_reason is not None:
            out["invalid_reason"] = self.invalid_reason
        return out


@dataclass
class MlpAuditResult:
    status: str  # "OK" | "UNSUPPORTED_MOE_OR_MISSING" | "SHAPE_MISMATCH" | "PARTIAL_SHAPE_MISMATCH" | "INVALID_TENSOR" | "QUANTIZATION_DIFF"
    sampled_layers: list[int]
    total_dense_down_proj_layers: int
    skipped_layers: list[int] = field(default_factory=list)
    n_touched_mlp: int = 0
    n_probed_mlp: int = 0
    peak_layer: int | None = None
    peak_rel_mlp_pct: float = 0.0
    peak_rel_attn_pct: float | None = None
    max_sampled_attn_rel_pct: float | None = None
    mlp_to_attn_rel_ratio: float | None = None
    attn_untouched_in_sample: bool = False
    top1_e_pct: float | None = None
    top4_e_pct: float | None = None
    top16_e_pct: float | None = None
    stable_rank: float | None = None
    pr_rank: float | None = None
    col_top10_e_pct: float | None = None
    classification: str = "NO_MLP_CHANGE_IN_SAMPLE"
    layers: list[MlpLayerRecord] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    streamed_mb: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "classification": self.classification,
            "sampled_layers": self.sampled_layers,
            "skipped_layers": self.skipped_layers,
            "total_dense_down_proj_layers": self.total_dense_down_proj_layers,
            "n_touched_mlp": self.n_touched_mlp,
            "n_probed_mlp": self.n_probed_mlp,
            "peak_layer": self.peak_layer,
            "peak_rel_mlp_pct": round(self.peak_rel_mlp_pct, 4),
            "peak_rel_attn_pct": round(self.peak_rel_attn_pct, 4) if self.peak_rel_attn_pct is not None else None,
            "max_sampled_attn_rel_pct": round(self.max_sampled_attn_rel_pct, 4)
            if self.max_sampled_attn_rel_pct is not None
            else None,
            "mlp_to_attn_rel_ratio": round(self.mlp_to_attn_rel_ratio, 3)
            if self.mlp_to_attn_rel_ratio is not None
            else None,
            "attn_untouched_in_sample": self.attn_untouched_in_sample,
            "top1_e_pct": round(self.top1_e_pct, 2) if self.top1_e_pct is not None else None,
            "top4_e_pct": round(self.top4_e_pct, 2) if self.top4_e_pct is not None else None,
            "top16_e_pct": round(self.top16_e_pct, 2) if self.top16_e_pct is not None else None,
            "stable_rank": round(self.stable_rank, 2) if self.stable_rank is not None else None,
            "pr_rank": round(self.pr_rank, 2) if self.pr_rank is not None else None,
            "col_top10_e_pct": round(self.col_top10_e_pct, 2) if self.col_top10_e_pct is not None else None,
            "layers": [r.to_dict() for r in self.layers],
            "notes": self.notes,
            "streamed_mb": round(self.streamed_mb, 2),
        }


@dataclass
class LockInResult:
    status: str  # "OK" | "SKIPPED"
    layer: int | None = None
    unembed_key: str | None = None
    final_norm_applied: bool = False
    n_neurons: int = 0
    n_vocab_scanned: int = 0
    total_vocab: int = 0
    full_vocab_scanned: bool = False
    threshold: float = DEFAULT_LOCKIN_THRESHOLD
    flagged: bool = False
    n_neurons_above_threshold: int = 0
    median_pos_cos: float = 0.0
    p99_pos_cos: float = 0.0
    max_pos_cos: float = 0.0
    top_neurons: list[dict[str, Any]] = field(default_factory=list)
    clean_ceiling_note: str = LOCKIN_CLEAN_CEILING_NOTE
    skipped_reason: str | None = None
    notes: list[str] = field(default_factory=list)
    streamed_mb: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        if self.status != "OK":
            return {
                "status": self.status,
                "skipped_reason": self.skipped_reason,
                "notes": self.notes,
                "streamed_mb": round(self.streamed_mb, 2),
            }
        return {
            "status": self.status,
            "layer": self.layer,
            "unembed_key": self.unembed_key,
            "final_norm_applied": self.final_norm_applied,
            "n_neurons": self.n_neurons,
            "n_vocab_scanned": self.n_vocab_scanned,
            "total_vocab": self.total_vocab,
            "full_vocab_scanned": self.full_vocab_scanned,
            "threshold": self.threshold,
            "flagged": self.flagged,
            "n_neurons_above_threshold": self.n_neurons_above_threshold,
            "median_pos_cos": round(self.median_pos_cos, 4),
            "p99_pos_cos": round(self.p99_pos_cos, 4),
            "max_pos_cos": round(self.max_pos_cos, 4),
            "top_neurons": self.top_neurons,
            "clean_ceiling_note": self.clean_ceiling_note,
            "notes": self.notes,
            "streamed_mb": round(self.streamed_mb, 2),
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
    target_commit: str | None = None
    ref_commit: str | None = None
    head_bottleneck: HeadBottleneckResult | None = None
    logit_lens: LogitLensResult | None = None
    mlp_audit: MlpAuditResult | None = None
    lockin: LockInResult | None = None
    coverage: dict[str, Any] = field(default_factory=dict)
    streamed_mb: float = 0.0
    elapsed_s: float = 0.0

    @property
    def has_issues(self) -> bool:
        return len(self.issue_tags) > 0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "target": self.target,
            "ref": self.ref,
            "target_commit": self.target_commit,
            "ref_commit": self.ref_commit,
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
            "coverage": self.coverage,
            "streamed_mb": round(self.streamed_mb, 2),
            "elapsed_s": round(self.elapsed_s, 2),
            "disk_bytes_written": 0,
        }
        if self.mlp_audit is not None:
            out["mlp_audit"] = self.mlp_audit.to_dict()
        if self.lockin is not None:
            out["lockin"] = self.lockin.to_dict()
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


def _parse_tiktoken_model(raw_text: str) -> dict[str, int]:
    """Parse OpenAI/Moonshot ``tiktoken.model`` lines (``<base64_token> <rank>``) with zero deps."""
    vocab: dict[str, int] = {}
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2:
            continue
        b64_tok, rank_str = parts
        try:
            rank = int(rank_str)
            if rank < 0:
                continue
            tok_str = base64.b64decode(b64_tok, validate=True).decode("utf-8")
        except Exception:
            continue
        if tok_str not in vocab:
            vocab[tok_str] = rank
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
    *,
    expected_commit: str | None = None,
    index: RemoteSafetensorsIndex | None = None,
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
        if not vocab:
            for rel in ("tiktoken.model", "tokenizer-compat/tiktoken.model"):
                fp = root / rel
                if fp.is_file():
                    try:
                        vocab = _parse_tiktoken_model(fp.read_text(encoding="utf-8"))
                        if vocab:
                            break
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

    seen_commit = (index.resolved_commit if index is not None else None) or expected_commit

    def _tok_url(rel_path: str) -> str:
        eff_rev = (index.effective_revision if index is not None else None) or seen_commit or revision
        return f"https://huggingface.co/{source}/resolve/{eff_rev}/{rel_path}"

    def _observe(commit: str | None, rel_path: str) -> None:
        nonlocal seen_commit
        seen_commit = _record_commit(seen_commit, commit, context=f"{source}/{rel_path}")
        if index is not None:
            index.record_commit(seen_commit, context=f"{source}/{rel_path}")

    vocab = {}
    cand_vocabs = (
        f"{prefix}vocab.json",
        "vocab.json",
        f"{prefix}tokenizer-compat/vocab.json",
        "tokenizer-compat/vocab.json",
    )
    for rel in dict.fromkeys(cand_vocabs):
        try:
            raw_bytes, commit = _http_get_with_commit(_tok_url(rel), timeout=15)
            _observe(commit, rel)
            raw = json.loads(raw_bytes.decode("utf-8"))
            if isinstance(raw, dict) and raw:
                vocab = {str(k): int(v) for k, v in raw.items() if isinstance(v, int)}
                break
        except RuntimeError:
            raise
        except Exception:
            pass

    if not vocab:
        for rel in dict.fromkeys((f"{prefix}tokenizer.json", "tokenizer.json")):
            try:
                raw_bytes, commit = _http_get_with_commit(_tok_url(rel), timeout=25)
                _observe(commit, rel)
                tj = json.loads(raw_bytes.decode("utf-8"))
                vocab = _parse_tokenizer_json(tj)
                if vocab:
                    break
            except RuntimeError:
                raise
            except Exception:
                pass

    if not vocab:
        for rel in dict.fromkeys(
            (
                f"{prefix}tiktoken.model",
                "tiktoken.model",
                f"{prefix}tokenizer-compat/tiktoken.model",
                "tokenizer-compat/tiktoken.model",
            )
        ):
            try:
                raw_bytes, commit = _http_get_with_commit(_tok_url(rel), timeout=25)
                _observe(commit, rel)
                vocab = _parse_tiktoken_model(raw_bytes.decode("utf-8", errors="ignore"))
                if vocab:
                    break
            except RuntimeError:
                raise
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
            raw_bytes, commit = _http_get_with_commit(_tok_url(rel), timeout=15)
            _observe(commit, rel)
            tc = json.loads(raw_bytes.decode("utf-8"))
            _merge_added_tokens_config(vocab, tc)
            break
        except RuntimeError:
            raise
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


def _is_gemma_rmsnorm(config: dict[str, Any] | None, norm_vec: torch.Tensor | None = None) -> bool:
    """HF Gemma/Gemma-2/Gemma-3/Gemma-4 safetensors RMSNorm applies ``(1.0 + weight)``."""
    if config:
        mtypes = [
            str(c.get("model_type", "")).lower()
            for c in (config, config.get("text_config"))
            if isinstance(c, dict)
        ]
        if any("gemma" in mt for mt in mtypes):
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
        self._vocab_cache: dict[str, int] | None = None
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
    def resolved_commit(self) -> str | None:
        if self.local is not None:
            return self.local.resolved_commit
        assert self.remote is not None
        return self.remote.resolved_commit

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

    def is_tensor_mlx_quantized(self, actual_key: str) -> bool:
        if self.local is not None:
            return self.local.is_tensor_mlx_quantized(actual_key)
        assert self.remote is not None
        return self.remote.is_tensor_mlx_quantized(actual_key)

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

        base_url = f"https://huggingface.co/{idx.repo_id}/resolve/{idx.effective_revision}"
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
        base_url = f"https://huggingface.co/{idx.repo_id}/resolve/{idx.effective_revision}"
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
            if row.numel() > 0 and is_mlx_row:
                sc, _ = _fetch_safetensors_row(idx, base_url, sk, rid)
                bi, _ = _fetch_safetensors_row(idx, base_url, bk, rid)
                nbytes += (sc.numel() + bi.numel()) * 2
                row = dequantize_mlx_affine(row, sc, bi, bits=mlx_bits, group_size=mlx_gs)
            return rid, row.float(), nbytes

        out_remote: dict[int, torch.Tensor] = {}
        total_bytes = 0
        rem_ids = valid_ids
        if idx.resolved_commit is None and valid_ids:
            rid0, row0, nb0 = _one(valid_ids[0])
            out_remote[rid0] = row0
            total_bytes += nb0
            rem_ids = valid_ids[1:]
        if rem_ids:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(rem_ids))) as pool:
                for rid, row, nb in pool.map(_one, rem_ids):
                    out_remote[rid] = row
                    total_bytes += nb
        return out_remote, total_bytes / (1024 * 1024)

    def get_tensor_shape(self, key: str) -> list[int] | None:
        if self.local is not None:
            return self.local.get_tensor_shape(key)
        assert self.remote is not None
        return get_hf_tensor_shape(self.remote, key)

    def get_logical_tensor_shape(self, key: str) -> list[int] | None:
        """Return logical (unpacked) tensor shape, accounting for MLX U32 column packing."""
        shape = self.get_tensor_shape(key)
        if shape is None or len(shape) < 2 or not self.is_tensor_mlx_quantized(key):
            return shape
        packed_cols = int(shape[-1])
        bits, gs = _mlx_quant_params(self.config)
        if bits is None:
            sc_shape = self.get_tensor_shape(f"{key[:-7]}.scales") if key.endswith(".weight") else None
            n_groups = int(sc_shape[-1]) if (sc_shape and len(sc_shape) >= 1) else 0
            if gs is not None and n_groups > 0:
                in_feat = n_groups * gs
                if in_feat > 0 and (packed_cols * 32) % in_feat == 0:
                    cand_b = (packed_cols * 32) // in_feat
                    if cand_b in (2, 4, 8):
                        bits = cand_b
            elif n_groups > 0:
                for cand_gs in (64, 128, 32):
                    in_feat = n_groups * cand_gs
                    if in_feat > 0 and (packed_cols * 32) % in_feat == 0:
                        cand_b = (packed_cols * 32) // in_feat
                        if cand_b in (2, 4, 8):
                            bits = cand_b
                            break
            if bits is None:
                bits = 4
        logical = list(shape)
        logical[-1] = packed_cols * (32 // int(bits))
        return logical

    def fetch_embed_rows(
        self,
        key: str,
        n_rows: int,
        row_offset: int = 0,
    ) -> tuple[torch.Tensor, float]:
        if self.local is not None:
            return self.local.read_tensor_rows(key, n_rows=n_rows, row_offset=row_offset), 0.0
        assert self.remote is not None
        return stream_hf_embed_rows(
            self.remote.repo_id,
            n_rows=n_rows,
            key=key,
            revision=self.remote.revision,
            prefix=self.remote.prefix,
            index=self.remote,
            row_offset=row_offset,
        )

    def load_vocab(self) -> dict[str, int]:
        if self._vocab_cache is None:
            if self.remote is not None:
                self._vocab_cache = load_vocab_lookup(
                    self.source_str,
                    revision=self.remote.effective_revision,
                    prefix=self.prefix,
                    expected_commit=self.remote.resolved_commit,
                    index=self.remote,
                )
            else:
                self._vocab_cache = load_vocab_lookup(
                    self.source_str, revision=self.revision, prefix=self.prefix
                )
        return self._vocab_cache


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
# Opt-in MLP-Channel Forensics (--include-down-proj) & L_last Lock-In (--check-lockin)
# ---------------------------------------------------------------------------

def _select_dense_down_proj_by_layer(tensor_names: list[str]) -> dict[int, str]:
    """Map ``layer_idx -> canonical_key`` for dense LLM ``mlp.down_proj`` / ``feed_forward.w2`` matrices.

    Explicitly excludes MoE experts (``.experts.`` / ``expert``) and vision/audio towers so MoE
    architectures degrade cleanly to ``UNSUPPORTED_MOE_OR_MISSING``.
    """
    layer_re = re.compile(r"(?:^|\.)layers\.(\d+)\.")
    out: dict[int, str] = {}
    for raw_key in tensor_names:
        low = raw_key.lower()
        if any(tok in low for tok in _NON_LLM_SUBSTRS):
            continue
        if ".experts." in low or "expert" in low or "block_sparse_moe" in low:
            continue
        ck = _canonicalize_key(raw_key)
        if not ck.endswith(_DOWN_PROJ_SUFFIXES):
            continue
        m = layer_re.search(ck)
        if m:
            L = int(m.group(1))
            if L not in out:
                out[L] = ck
    return out


def _find_exact_final_norm_key(by_canon: dict[str, str]) -> str | None:
    """Resolve the model's final RMSNorm/LayerNorm key strictly by exact canonical name."""
    for cand in ("model.norm.weight", "transformer.ln_f.weight", "norm.weight"):
        if cand in by_canon:
            return cand
    return None


def _exact_gram_spectrum(diff: torch.Tensor) -> dict[str, float]:
    """Exact singular-value spectrum via Gram-matrix eigendecomposition (noise-proof; no Shannon erank)."""
    if diff.ndim != 2 or min(diff.shape) < 1 or not torch.isfinite(diff).all():
        return {
            "top1_e_pct": 0.0,
            "top4_e_pct": 0.0,
            "top16_e_pct": 0.0,
            "stable_rank": 0.0,
            "pr_rank": 0.0,
            "col_top10_e_pct": 0.0,
        }

    # Compute column energy and total Frobenius norm in FP64 without additive absolute floors
    d_abs_max = float(diff.abs().max().item())
    if d_abs_max == 0.0:
        return {
            "top1_e_pct": 0.0,
            "top4_e_pct": 0.0,
            "top16_e_pct": 0.0,
            "stable_rank": 0.0,
            "pr_rank": 0.0,
            "col_top10_e_pct": 0.0,
        }

    # Normalize by max element first so tiny deltas (e.g. 1e-9) never underflow or distort ratios
    scaled = diff.float() / d_abs_max
    col_e = scaled.double().pow(2).sum(dim=0)
    col_tot = float(col_e.sum().item())
    if col_tot <= 0.0:
        return {
            "top1_e_pct": 0.0,
            "top4_e_pct": 0.0,
            "top16_e_pct": 0.0,
            "stable_rank": 0.0,
            "pr_rank": 0.0,
            "col_top10_e_pct": 0.0,
        }
    k_col = min(10, int(col_e.numel()))
    col_top10_e_pct = 100.0 * float(torch.topk(col_e, k=k_col).values.sum().item()) / col_tot

    m, n = int(scaled.shape[0]), int(scaled.shape[1])
    if min(m, n) == 1:
        return {
            "top1_e_pct": 100.0,
            "top4_e_pct": 100.0,
            "top16_e_pct": 100.0,
            "stable_rank": 1.0,
            "pr_rank": 1.0,
            "col_top10_e_pct": col_top10_e_pct,
        }

    frob_scaled = float(np.sqrt(col_tot))
    Ms = scaled / frob_scaled
    G = (Ms @ Ms.T) if m <= n else (Ms.T @ Ms)
    G_eig = G.double() if min(m, n) <= 1024 else G
    lam = torch.linalg.eigvalsh(G_eig).flip(0).clamp(min=0.0)
    tot = float(lam.sum().item())
    l0 = float(lam[0].item())
    if tot <= 0.0 or l0 <= 0.0:
        return {
            "top1_e_pct": 0.0,
            "top4_e_pct": 0.0,
            "top16_e_pct": 0.0,
            "stable_rank": 0.0,
            "pr_rank": 0.0,
            "col_top10_e_pct": col_top10_e_pct,
        }
    top1 = float(l0 / tot)
    top4 = float(lam[: min(4, int(lam.numel()))].sum().item() / tot)
    top16 = float(lam[: min(16, int(lam.numel()))].sum().item() / tot)
    srank = tot / l0
    lam_sq_sum = float(lam.pow(2).sum().item())
    pr_rank = (tot * tot) / lam_sq_sum if lam_sq_sum > 0.0 else 0.0
    return {
        "top1_e_pct": top1 * 100.0,
        "top4_e_pct": top4 * 100.0,
        "top16_e_pct": top16 * 100.0,
        "stable_rank": srank,
        "pr_rank": pr_rank,
        "col_top10_e_pct": col_top10_e_pct,
    }


def analyze_mlp_channel(
    tgt_src: _AutopsySource,
    ref_src: _AutopsySource,
    t_by_canon: dict[str, str],
    r_by_canon: dict[str, str],
    o_by_l: dict[int, str],
    o_rel_by_l: dict[int, float],
    *,
    layers: list[int] | None = None,
    norm_max_rel: float = 0.0,
    v_proj_rel_pct: float | None = None,
    other_channels_changed: bool = False,
) -> tuple[MlpAuditResult, float, list[int], list[str], list[str]]:
    """Stream paired dense ``mlp.down_proj`` layers one pair at a time and analyze peak ΔW_down.

    Memory stays bounded with respect to the number of sampled MLP layers (retaining only the
    single peak delta tensor for exact Gram-matrix analysis).
    Returns ``(MlpAuditResult, streamed_mb, extra_o_proj_layers_probed, shape_mismatch_notes, invalid_notes)``.
    """
    t_down = _select_dense_down_proj_by_layer(tgt_src.tensor_names)
    r_down = _select_dense_down_proj_by_layer(ref_src.tensor_names)
    shared_down = {L: ck for L, ck in t_down.items() if L in r_down and ck == r_down[L]}
    avail_down = sorted(shared_down.keys())

    if not avail_down:
        return (
            MlpAuditResult(
                status="UNSUPPORTED_MOE_OR_MISSING",
                sampled_layers=[],
                total_dense_down_proj_layers=0,
                skipped_layers=sorted(set(layers)) if layers is not None else [],
                classification="MLP_CHANNEL_UNSUPPORTED",
                notes=[
                    "No shared dense mlp.down_proj / feed_forward.w2 tensors found "
                    "(e.g. MoE routed experts or incompatible architecture)."
                ],
            ),
            0.0,
            [],
            [],
            [],
        )

    skipped_layers: list[int] = []
    if layers is not None:
        req = sorted(set(layers))
        probe_ls = [L for L in req if L in shared_down]
        skipped_layers = [L for L in req if L not in shared_down]
        if not probe_ls:
            return (
                MlpAuditResult(
                    status="UNSUPPORTED_MOE_OR_MISSING",
                    sampled_layers=[],
                    total_dense_down_proj_layers=len(avail_down),
                    skipped_layers=skipped_layers,
                    classification="MLP_CHANNEL_UNSUPPORTED",
                    notes=[f"None of requested --layers {req} have shared dense down_proj tensors."],
                ),
                0.0,
                [],
                [],
                [],
            )
    elif len(avail_down) <= 6:
        probe_ls = list(avail_down)
    else:
        wanted = (*DEFAULT_MLP_SAMPLE_LAYERS, avail_down[-1])
        probe_ls = sorted({L for L in wanted if L in shared_down})

    mlp_mb = 0.0
    records: list[MlpLayerRecord] = []
    valid_layers: list[int] = []
    shape_mismatch_notes: list[str] = []
    invalid_notes: list[str] = []
    peak_L: int | None = None
    peak_rel: float = -1.0
    peak_cos: float = 1.0
    peak_diff: torch.Tensor | None = None
    peak_shape: tuple[int, int] | None = None
    peak_is_unquant = False
    mlx_quant_changed_layers: list[int] = []
    unquant_changed_layers: list[int] = []
    n_touched = 0

    # Stream strictly one (target, ref) down_proj pair at a time so MLP memory stays bounded per layer
    for L in probe_ls:
        ck = shared_down[L]
        t_one, mb1 = tgt_src.fetch_tensors([t_by_canon[ck]])
        r_one, mb2 = ref_src.fetch_tensors([r_by_canon[ck]])
        mlp_mb += mb1 + mb2

        tk, rk = t_by_canon[ck], r_by_canon[ck]
        if tk not in t_one or rk not in r_one:
            skipped_layers.append(L)
            del t_one, r_one
            continue

        tv = t_one[tk].float()
        rv = r_one[rk].float()
        f = compare_tensors_forensics(tv, rv, compute_svd=False)
        if "shape_mismatch" in f:
            sm = f["shape_mismatch"]
            skipped_layers.append(L)
            shape_mismatch_notes.append(f"L{L}.down_proj({sm[0]} vs {sm[1]})")
            records.append(
                MlpLayerRecord(
                    layer=L,
                    down_proj_rel_pct=0.0,
                    o_proj_rel_pct=o_rel_by_l.get(L),
                    norm_ratio=0.0,
                    cosine=0.0,
                    shape_mismatch=sm,
                )
            )
            del tv, rv, t_one, r_one
            continue

        if "invalid_tensor" in f:
            inv = str(f["invalid_tensor"])
            skipped_layers.append(L)
            invalid_notes.append(f"L{L}.down_proj({inv})")
            records.append(
                MlpLayerRecord(
                    layer=L,
                    down_proj_rel_pct=0.0,
                    o_proj_rel_pct=o_rel_by_l.get(L),
                    norm_ratio=0.0,
                    cosine=0.0,
                    invalid_reason=inv,
                )
            )
            del tv, rv, t_one, r_one
            continue

        if tv.ndim != 2:
            skipped_layers.append(L)
            invalid_notes.append(f"L{L}.down_proj(unexpected_ndim={tv.ndim})")
            records.append(
                MlpLayerRecord(
                    layer=L,
                    down_proj_rel_pct=0.0,
                    o_proj_rel_pct=o_rel_by_l.get(L),
                    norm_ratio=0.0,
                    cosine=0.0,
                    invalid_reason=f"unexpected_ndim_{tv.ndim}",
                )
            )
            del tv, rv, t_one, r_one
            continue

        valid_layers.append(L)
        rel_pct = float(f["rel_diff"]) * 100.0
        cos_v = float(f["cosine"])
        is_mlx_q_layer = (
            tgt_src.is_tensor_mlx_quantized(tk)
            and not ref_src.is_tensor_mlx_quantized(rk)
        )
        if rel_pct >= 0.05:
            n_touched += 1
            if is_mlx_q_layer:
                mlx_quant_changed_layers.append(L)
            else:
                unquant_changed_layers.append(L)
        records.append(
            MlpLayerRecord(
                layer=L,
                down_proj_rel_pct=rel_pct,
                o_proj_rel_pct=o_rel_by_l.get(L),
                norm_ratio=float(f["norm_ratio"]),
                cosine=cos_v,
            )
        )

        # In mixed-format MLX checkpoints, prioritize unquantized changed layers so a real
        # unquantized MLP edit is never masked behind quantization noise on another layer.
        prefer_this = False
        if not is_mlx_q_layer and rel_pct >= 0.05:
            if not peak_is_unquant or rel_pct > peak_rel:
                prefer_this = True
        elif not peak_is_unquant and rel_pct > peak_rel:
            prefer_this = True

        if prefer_this:
            diff_cand = tv - rv
            if peak_diff is not None:
                del peak_diff
            peak_diff = diff_cand
            peak_L = L
            peak_rel = rel_pct
            peak_cos = cos_v
            peak_shape = (int(tv.shape[0]), int(tv.shape[1]))
            peak_is_unquant = (not is_mlx_q_layer) and (rel_pct >= 0.05)

        del tv, rv, t_one, r_one
        gc.collect()

    n_valid = len(valid_layers)
    if n_valid == 0:
        if peak_diff is not None:
            del peak_diff
        if invalid_notes:
            st, cl = "INVALID_TENSOR", "MLP_INVALID_TENSOR"
            ns = [f"Invalid/non-finite down_proj tensor(s): {', '.join(invalid_notes)}"]
        elif shape_mismatch_notes:
            st, cl = "SHAPE_MISMATCH", "MLP_SHAPE_MISMATCH"
            ns = [f"Incompatible down_proj shapes: {', '.join(shape_mismatch_notes)}"]
        else:
            st, cl = "UNSUPPORTED_MOE_OR_MISSING", "MLP_CHANNEL_UNSUPPORTED"
            ns = ["Could not stream any valid shared down_proj pairs."]
        return (
            MlpAuditResult(
                status=st,
                sampled_layers=[],
                skipped_layers=sorted(set(skipped_layers)),
                total_dense_down_proj_layers=len(avail_down),
                n_probed_mlp=0,
                classification=cl,
                layers=records,
                notes=ns,
                streamed_mb=mlp_mb,
            ),
            mlp_mb,
            [],
            shape_mismatch_notes,
            invalid_notes,
        )

    # Ensure we have same-layer attention o_proj diff at peak_L (fetch 1 pair if peak_L wasn't in Stage 4)
    extra_o_layers: list[int] = []
    peak_attn_rel: float | None = o_rel_by_l.get(peak_L) if peak_L is not None else None
    if peak_L is not None and peak_attn_rel is None and peak_L in o_by_l:
        ck_o = o_by_l[peak_L]
        to_one, mb1 = tgt_src.fetch_tensors([t_by_canon[ck_o]])
        ro_one, mb2 = ref_src.fetch_tensors([r_by_canon[ck_o]])
        mlp_mb += mb1 + mb2
        if t_by_canon[ck_o] in to_one and r_by_canon[ck_o] in ro_one:
            fo = compare_tensors_forensics(to_one[t_by_canon[ck_o]], ro_one[r_by_canon[ck_o]], compute_svd=False)
            if "shape_mismatch" in fo:
                sm = fo["shape_mismatch"]
                shape_mismatch_notes.append(f"L{peak_L}.o_proj({sm[0]} vs {sm[1]})")
            elif "invalid_tensor" in fo:
                invalid_notes.append(f"L{peak_L}.o_proj({fo['invalid_tensor']})")
            else:
                peak_attn_rel = float(fo["rel_diff"]) * 100.0
                extra_o_layers.append(peak_L)
                for rec in records:
                    if rec.layer == peak_L:
                        rec.o_proj_rel_pct = peak_attn_rel
        del to_one, ro_one

    all_attn_rels = list(o_rel_by_l.values())
    if peak_attn_rel is not None:
        all_attn_rels.append(peak_attn_rel)
    if v_proj_rel_pct is not None:
        all_attn_rels.append(v_proj_rel_pct)
    max_sampled_attn_rel = max(all_attn_rels) if all_attn_rels else None
    attn_untouched = (max_sampled_attn_rel is not None) and (max_sampled_attn_rel < 0.01)

    mlp_to_attn_ratio: float | None = None
    if peak_attn_rel is not None and peak_attn_rel >= 1e-4:
        mlp_to_attn_ratio = peak_rel / peak_attn_rel

    notes: list[str] = []
    unexamined = len(avail_down) - n_valid
    if unexamined > 0:
        notes.append(
            f"Sampled {n_valid}/{len(avail_down)} dense down_proj layers ({valid_layers}); "
            f"{unexamined} layers were not compared."
        )
    if shape_mismatch_notes:
        notes.append(f"Incompatible shapes on sampled layer(s): {', '.join(shape_mismatch_notes)}.")
    if invalid_notes:
        notes.append(f"Invalid/non-finite tensor(s) encountered: {', '.join(invalid_notes)}.")

    base_status = "INVALID_TENSOR" if invalid_notes else ("PARTIAL_SHAPE_MISMATCH" if shape_mismatch_notes else "OK")

    if peak_rel < 0.05 or peak_diff is None:
        if peak_diff is not None:
            del peak_diff
            gc.collect()
        return (
            MlpAuditResult(
                status=base_status,
                sampled_layers=valid_layers,
                skipped_layers=sorted(set(skipped_layers)),
                total_dense_down_proj_layers=len(avail_down),
                n_touched_mlp=n_touched,
                n_probed_mlp=n_valid,
                peak_layer=peak_L,
                peak_rel_mlp_pct=max(peak_rel, 0.0),
                peak_rel_attn_pct=peak_attn_rel,
                max_sampled_attn_rel_pct=max_sampled_attn_rel,
                mlp_to_attn_rel_ratio=mlp_to_attn_ratio,
                attn_untouched_in_sample=attn_untouched,
                classification="NO_MLP_CHANGE_IN_SAMPLE" if base_status == "OK" else f"MLP_{base_status}",
                layers=records,
                notes=notes,
                streamed_mb=mlp_mb,
            ),
            mlp_mb,
            extra_o_layers,
            shape_mismatch_notes,
            invalid_notes,
        )

    spec = _exact_gram_spectrum(peak_diff)
    m_dim, n_dim = peak_shape if peak_shape is not None else (int(peak_diff.shape[0]), int(peak_diff.shape[1]))
    del peak_diff
    gc.collect()

    top1_e = spec["top1_e_pct"]
    top4_e = spec["top4_e_pct"]
    top16_e = spec["top16_e_pct"]
    srank = spec["stable_rank"]
    pr_rank = spec["pr_rank"]
    col10_e = spec["col_top10_e_pct"]

    min_dim = min(m_dim, n_dim)
    uniform_col10_pct = 100.0 * min(10, n_dim) / max(n_dim, 1)
    is_col_concentrated = col10_e >= 50.0 and col10_e >= 3.0 * uniform_col10_pct
    is_low_rank = (
        (top4_e >= 40.0 and srank <= max(10.0, 0.20 * min_dim))
        or (top4_e >= 35.0 and srank <= 10.0 and min_dim >= 128)
    )

    assert peak_L is not None
    peak_ck = shared_down[peak_L]
    peak_is_mlx_quant = (
        tgt_src.is_tensor_mlx_quantized(t_by_canon[peak_ck])
        and not ref_src.is_tensor_mlx_quantized(r_by_canon[peak_ck])
    )
    plausible_quant_error = (peak_cos >= 0.70) and (peak_rel <= 65.0)
    if mlx_quant_changed_layers and unquant_changed_layers:
        notes.append(
            f"Mixed MLX/unquantized MLP checkpoint: evaluated unquantized changed layer L{peak_L} "
            f"rather than MLX-quantized layer(s) {mlx_quant_changed_layers}."
        )

    status = base_status
    if (
        base_status == "OK"
        and peak_is_mlx_quant
        and not unquant_changed_layers
        and plausible_quant_error
        and norm_max_rel < 0.005
        and top4_e < 20.0
    ):
        status = "QUANTIZATION_DIFF"
        classification = "MLP_QUANTIZATION_DIFF"
        notes.append(
            "Target peak down_proj is stored in MLX quantized format while ref is unquantized; "
            "diffuse difference magnitude is consistent with quantization error."
        )
    elif is_col_concentrated:
        classification = "CONCENTRATED_MLP_COLUMN_EDIT"
        notes.append(MLP_INTERPRETATION_NOTE)
    elif is_low_rank:
        classification = "CONCENTRATED_MLP_DELTA"
        notes.append(MLP_INTERPRETATION_NOTE)
    elif attn_untouched and not other_channels_changed:
        classification = "DIFFUSE_MLP_DELTA_ONLY_IN_SAMPLE"
        notes.append(MLP_INTERPRETATION_NOTE)
    else:
        classification = "DIFFUSE_MULTI_CHANNEL_DELTA"

    if not is_col_concentrated and not is_low_rank and (peak_cos < 0.50 or peak_rel > 65.0):
        notes.append(
            f"Large or weakly correlated down_proj difference (rel={peak_rel:.2f}%, cos={peak_cos:.4f}) "
            "suggests an unrelated/different parent checkpoint or heavy retraining rather than quantization noise."
        )

    return (
        MlpAuditResult(
            status=status,
            sampled_layers=valid_layers,
            skipped_layers=sorted(set(skipped_layers)),
            total_dense_down_proj_layers=len(avail_down),
            n_touched_mlp=n_touched,
            n_probed_mlp=n_valid,
            peak_layer=peak_L,
            peak_rel_mlp_pct=peak_rel,
            peak_rel_attn_pct=peak_attn_rel,
            max_sampled_attn_rel_pct=max_sampled_attn_rel,
            mlp_to_attn_rel_ratio=mlp_to_attn_ratio,
            attn_untouched_in_sample=attn_untouched,
            top1_e_pct=top1_e,
            top4_e_pct=top4_e,
            top16_e_pct=top16_e,
            stable_rank=srank,
            pr_rank=pr_rank,
            col_top10_e_pct=col10_e,
            classification=classification,
            layers=records,
            notes=notes,
            streamed_mb=mlp_mb,
        ),
        mlp_mb,
        extra_o_layers,
        shape_mismatch_notes,
        invalid_notes,
    )


def analyze_last_layer_lockin(
    tgt_src: _AutopsySource,
    ref_src: _AutopsySource,
    t_by_canon: dict[str, str],
    *,
    threshold: float = DEFAULT_LOCKIN_THRESHOLD,
    prefix_rows: int = DEFAULT_LOCKIN_PREFIX_ROWS,
    chunk_rows: int = 32_768,
) -> tuple[LockInResult, float]:
    """Experimental ``L_last`` scale-invariant lexical lock-in check (zero-parent, chunked vocab scan).

    Verifies that the model's actual final transformer layer uses a dense ``mlp.down_proj`` matrix,
    then measures ``max_v cos(W_down[L_last][:, j], E_eff[v])`` across the first ``prefix_rows`` tokens
    of the target's unembedding matrix. If any neuron crosses ``threshold`` (default ``0.90``),
    streams the remaining vocabulary in ``chunk_rows`` slices so rare high-ID tokens are also recovered.
    Strictly informational (never affects ``issue_tags`` or exit code).
    """
    if not (isinstance(threshold, (int, float)) and math.isfinite(float(threshold)) and 0.0 < float(threshold) <= 1.0):
        raise ValueError(f"lockin_threshold must be finite and in (0, 1], got {threshold!r}")
    threshold = float(threshold)

    t_down = _select_dense_down_proj_by_layer(tgt_src.tensor_names)
    inferred_n = infer_num_layers(tgt_src.tensor_names, config=tgt_src.config)
    lpat = re.compile(r"(?:^|\.)(?:layers|blk|h)\.(\d+)\.")
    all_l_idxs = [
        int(m.group(1))
        for name in tgt_src.tensor_names
        if not any(tok in name.lower() for tok in _NON_LLM_SUBSTRS) and (m := lpat.search(name))
    ]
    max_any_l = max(all_l_idxs) if all_l_idxs else -1
    actual_last_L = max(inferred_n - 1, max_any_l)

    if actual_last_L < 0 or actual_last_L not in t_down:
        reason = (
            f"final transformer layer L{actual_last_L} has no dense mlp.down_proj (e.g. MoE or hybrid layout)"
            if actual_last_L >= 0
            else "no dense final-layer mlp.down_proj found (e.g. MoE architecture)"
        )
        return (
            LockInResult(
                status="SKIPPED",
                layer=(actual_last_L if actual_last_L >= 0 else None),
                threshold=threshold,
                skipped_reason=reason,
            ),
            0.0,
        )

    last_L = actual_last_L
    down_ck = t_down[last_L]

    unembed_ck = (
        "lm_head.weight"
        if "lm_head.weight" in t_by_canon
        else ("model.embed_tokens.weight" if "model.embed_tokens.weight" in t_by_canon else None)
    )
    if unembed_ck is None:
        return (
            LockInResult(
                status="SKIPPED",
                layer=last_L,
                threshold=threshold,
                skipped_reason="no target lm_head.weight or model.embed_tokens.weight found",
            ),
            0.0,
        )

    lockin_mb = 0.0
    notes: list[str] = []
    down_map, mb_d = tgt_src.fetch_tensors([t_by_canon[down_ck]])
    lockin_mb += mb_d
    if t_by_canon[down_ck] not in down_map:
        return (
            LockInResult(
                status="SKIPPED",
                layer=last_L,
                threshold=threshold,
                skipped_reason=f"could not load target {down_ck}",
                streamed_mb=lockin_mb,
            ),
            lockin_mb,
        )

    W_down = down_map[t_by_canon[down_ck]].float()
    if W_down.ndim != 2 or min(W_down.shape) < 1:
        return (
            LockInResult(
                status="INVALID_TENSOR",
                layer=last_L,
                threshold=threshold,
                skipped_reason=f"unexpected down_proj shape {list(W_down.shape)}",
                streamed_mb=lockin_mb,
            ),
            lockin_mb,
        )
    if not torch.isfinite(W_down).all():
        return (
            LockInResult(
                status="INVALID_TENSOR",
                layer=last_L,
                threshold=threshold,
                skipped_reason=f"non-finite values in target L{last_L} down_proj",
                streamed_mb=lockin_mb,
            ),
            lockin_mb,
        )

    hidden_dim, n_neurons = int(W_down.shape[0]), int(W_down.shape[1])

    # Fold Gemma-style post_feedforward_layernorm on L_last when present
    post_ffn_ck = f"model.layers.{last_L}.post_feedforward_layernorm.weight"
    if post_ffn_ck in t_by_canon:
        p_map, mb_p = tgt_src.fetch_tensors([t_by_canon[post_ffn_ck]])
        lockin_mb += mb_p
        p_vec = p_map.get(t_by_canon[post_ffn_ck])
        if p_vec is not None and p_vec.numel() == hidden_dim:
            pf = p_vec.float().reshape(hidden_dim)
            if not torch.isfinite(pf).all():
                return (
                    LockInResult(
                        status="INVALID_TENSOR",
                        layer=last_L,
                        threshold=threshold,
                        skipped_reason=f"non-finite values in L{last_L} post_feedforward_layernorm",
                        streamed_mb=lockin_mb,
                    ),
                    lockin_mb,
                )
            if _is_gemma_rmsnorm(tgt_src.config, pf):
                if float(pf.mean().item()) >= 0.5:
                    notes.append(
                        f"Applied Gemma (1 + w) semantics to L{last_L} post_feedforward_layernorm "
                        "per model_type (stored mean >= 0.5)."
                    )
                pf = pf + 1.0
            W_down = W_down * pf.unsqueeze(1)

    col_norms = W_down.norm(dim=0)
    col_med = float(col_norms.median().item()) + 1e-12
    W_u = W_down / col_norms.unsqueeze(0).clamp(min=1e-8)
    del W_down, down_map

    # Exact final RMSNorm lookup (never suffix-matches layer norms)
    final_norm = torch.ones(hidden_dim, dtype=torch.float32)
    final_norm_applied = False
    fn_ck = _find_exact_final_norm_key(t_by_canon)
    if fn_ck is not None:
        fn_map, mb_n = tgt_src.fetch_tensors([t_by_canon[fn_ck]])
        lockin_mb += mb_n
        fn_raw = fn_map.get(t_by_canon[fn_ck])
        if fn_raw is not None and fn_raw.numel() == hidden_dim:
            fn = fn_raw.float().reshape(hidden_dim)
            if not torch.isfinite(fn).all():
                return (
                    LockInResult(
                        status="INVALID_TENSOR",
                        layer=last_L,
                        threshold=threshold,
                        skipped_reason="non-finite values in target final_norm",
                        streamed_mb=lockin_mb,
                    ),
                    lockin_mb,
                )
            if _is_gemma_rmsnorm(tgt_src.config, fn):
                if float(fn.mean().item()) >= 0.5:
                    notes.append(
                        "Applied Gemma (1 + w) semantics to final_norm per model_type (stored mean >= 0.5)."
                    )
                fn = fn + 1.0
            final_norm = fn
            final_norm_applied = True
        else:
            notes.append("Target final_norm shape did not match hidden_dim; evaluated using raw unembedding norms.")
    else:
        notes.append("Target final_norm tensor not found; evaluated using raw unembedding norms.")

    u_actual = t_by_canon[unembed_ck]
    u_shape = tgt_src.get_tensor_shape(u_actual)
    total_vocab = int(u_shape[0]) if (u_shape and len(u_shape) >= 2) else prefix_rows

    first_take = min(int(prefix_rows), total_vocab)
    E_first, mb_e = tgt_src.fetch_embed_rows(u_actual, n_rows=first_take, row_offset=0)
    lockin_mb += mb_e
    if E_first.ndim != 2 or int(E_first.shape[1]) != hidden_dim or int(E_first.shape[0]) == 0:
        return (
            LockInResult(
                status="SHAPE_MISMATCH" if (E_first.ndim == 2 and int(E_first.shape[0]) > 0) else "INVALID_TENSOR",
                layer=last_L,
                unembed_key=unembed_ck,
                threshold=threshold,
                skipped_reason=(
                    f"unembedding width ({list(E_first.shape)}) incompatible with L{last_L} down_proj ({hidden_dim})"
                ),
                streamed_mb=lockin_mb,
            ),
            lockin_mb,
        )
    if not torch.isfinite(E_first).all():
        return (
            LockInResult(
                status="INVALID_TENSOR",
                layer=last_L,
                unembed_key=unembed_ck,
                threshold=threshold,
                skipped_reason="non-finite values in target unembedding prefix",
                streamed_mb=lockin_mb,
            ),
            lockin_mb,
        )

    best_pos = torch.full((n_neurons,), -2.0, dtype=torch.float32)
    best_pos_tok = torch.zeros(n_neurons, dtype=torch.long)

    def _consume_chunk(E_raw: torch.Tensor, row_offset: int) -> None:
        E_eff = E_raw.float() * final_norm.unsqueeze(0)
        E_u = E_eff / E_eff.norm(dim=1, keepdim=True).clamp(min=1e-8)
        del E_eff
        for s in range(0, int(E_u.shape[0]), 8192):
            e = min(s + 8192, int(E_u.shape[0]))
            sims = E_u[s:e] @ W_u
            p_vals, p_idxs = sims.max(dim=0)
            pm = p_vals > best_pos
            best_pos[pm] = p_vals[pm]
            best_pos_tok[pm] = p_idxs[pm] + row_offset + s
            del sims
        del E_u

    _consume_chunk(E_first, 0)
    n_scanned = int(E_first.shape[0])
    del E_first
    gc.collect()

    full_vocab_scanned = n_scanned >= total_vocab
    # Stage 2: stream remaining vocab ONLY when Stage 1 crosses threshold (clean models pay 0 extra bandwidth!)
    if not full_vocab_scanned and float(best_pos.max().item()) >= threshold:
        cur = n_scanned
        while cur < total_vocab:
            take = min(int(chunk_rows), total_vocab - cur)
            E_chunk, mb_c = tgt_src.fetch_embed_rows(u_actual, n_rows=take, row_offset=cur)
            lockin_mb += mb_c
            if int(E_chunk.shape[0]) == 0:
                break
            if not torch.isfinite(E_chunk).all():
                del E_chunk, W_u
                gc.collect()
                return (
                    LockInResult(
                        status="INVALID_TENSOR",
                        layer=last_L,
                        unembed_key=unembed_ck,
                        threshold=threshold,
                        skipped_reason=f"non-finite values in target unembedding rows [{cur}:{cur + take}]",
                        streamed_mb=lockin_mb,
                    ),
                    lockin_mb,
                )
            _consume_chunk(E_chunk, cur)
            cur += int(E_chunk.shape[0])
            del E_chunk
            gc.collect()
        n_scanned = cur
        full_vocab_scanned = n_scanned >= total_vocab
    elif not full_vocab_scanned:
        notes.append(
            f"Scanned first {n_scanned:,}/{total_vocab:,} vocab tokens (no neuron crossed {threshold:.2f}, "
            "so full-vocab follow-up was skipped; tokens solely above the prefix cap are not scanned)."
        )

    del W_u
    gc.collect()

    vocab = tgt_src.load_vocab() or ref_src.load_vocab()
    id_to_tok: dict[int, str] = {}
    for raw_t, tid in vocab.items():
        if tid not in id_to_tok:
            id_to_tok[tid] = _display_token(raw_t)

    pos_arr = best_pos.numpy()
    above_mask = pos_arr >= threshold
    n_above = int(above_mask.sum())
    max_cos = float(pos_arr.max()) if pos_arr.size else 0.0
    p99_cos = float(np.percentile(pos_arr, 99)) if pos_arr.size else 0.0
    med_cos = float(np.median(pos_arr)) if pos_arr.size else 0.0
    flagged = max_cos >= threshold

    top_k = min(n_neurons, max(5, n_above, min(20, n_above + 2)))
    top_idxs = np.argsort(pos_arr)[::-1][:top_k]
    top_neurons = [
        {
            "neuron": int(j),
            "max_cos": round(float(pos_arr[j]), 4),
            "col_norm": round(float(col_norms[j].item()), 3),
            "norm_over_med": round(float(col_norms[j].item() / col_med), 2),
            "token": id_to_tok.get(int(best_pos_tok[j].item()), f"<{int(best_pos_tok[j].item())}>"),
            "tok_id": int(best_pos_tok[j].item()),
        }
        for j in top_idxs
    ]

    return (
        LockInResult(
            status="OK",
            layer=last_L,
            unembed_key=unembed_ck,
            final_norm_applied=final_norm_applied,
            n_neurons=n_neurons,
            n_vocab_scanned=n_scanned,
            total_vocab=total_vocab,
            full_vocab_scanned=full_vocab_scanned,
            threshold=threshold,
            flagged=flagged,
            n_neurons_above_threshold=n_above,
            median_pos_cos=med_cos,
            p99_pos_cos=p99_cos,
            max_pos_cos=max_cos,
            top_neurons=top_neurons,
            notes=notes,
            streamed_mb=lockin_mb,
        ),
        lockin_mb,
    )


# ---------------------------------------------------------------------------
# Main 6-stage (+ optional --include-down-proj / --check-lockin / --decode) Static Forensic Autopsy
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
    include_down_proj: bool = False,
    check_lockin: bool = False,
    lockin_threshold: float = DEFAULT_LOCKIN_THRESHOLD,
) -> AutopsyReport:
    """Run a zero-full-download forensic autopsy (plus optional MLP, lock-in, and ``--decode`` diagnostics).

    Both ``target`` and ``ref`` may be Hugging Face repository IDs or local ``.safetensors``
    files / sharded checkpoint directories. Remote checkpoints stream strictly via HTTP Range
    into RAM (0 bytes of model shards written to disk).
    """
    if check_lockin and not (
        isinstance(lockin_threshold, (int, float))
        and math.isfinite(float(lockin_threshold))
        and 0.0 < float(lockin_threshold) <= 1.0
    ):
        raise ValueError(f"lockin_threshold must be finite and in (0, 1], got {lockin_threshold!r}")

    t0 = time.time()
    total_mb = 0.0
    shape_mismatch_notes: list[str] = []
    invalid_tensor_notes: list[str] = []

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
    norm_valid_cnt = 0
    for ck in pick_norms:
        tk, rk = t_by_canon[ck], r_by_canon[ck]
        if tk not in tn_map or rk not in rn_map:
            continue
        tv, rv = tn_map[tk], rn_map[rk]
        f = compare_tensors_forensics(tv, rv, compute_svd=False)
        if "shape_mismatch" in f:
            sm = f["shape_mismatch"]
            shape_mismatch_notes.append(f"{ck}({sm[0]} vs {sm[1]})")
            continue
        if "invalid_tensor" in f:
            invalid_tensor_notes.append(f"{ck}({f['invalid_tensor']})")
            continue
        norm_valid_cnt += 1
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

    if pick_norms and norm_valid_cnt == 0:
        norm_verdict = "INVALID_OR_INCOMPATIBLE_NORMS"
    elif pick_norms and norm_exact_cnt == len(pick_norms):
        norm_verdict = "EXACT_BASE_MATCH (0.0000%)"
    elif pick_norms and dtype_downgrade and norm_cast_exact_cnt == len(pick_norms):
        norm_verdict = f"EXACT_BASE_MATCH_MODULO_F16_CAST (rel={norm_max_rel * 100:.4f}%)"
    elif pick_norms and norm_valid_cnt == len(pick_norms) and "BF16" in r_dtypes and norm_max_rel < 0.0025 and max_ulp_jump <= 1:
        mean_nz = float(np.mean(ulp_nz_fracs)) * 100.0 if ulp_nz_fracs else 0.0
        norm_verdict = f"SYMMETRIC_1ULP_BLEND (rel={norm_max_rel * 100:.3f}%, ~{mean_nz:.1f}% nz)"
    elif norm_valid_cnt < len(pick_norms):
        norm_verdict = f"INCOMPLETE_NORM_COMPARISON ({norm_valid_cnt}/{len(pick_norms)} valid, rel={norm_max_rel * 100:.2f}%)"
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

    skipped_o_layers: list[int] = []
    if layers is not None:
        req_ls = sorted(set(layers))
        probe_ls = [L for L in req_ls if L in o_by_l]
        skipped_o_layers = [L for L in req_ls if L not in o_by_l]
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
            skipped_o_layers.append(L)
            shape_mismatch_notes.append(f"L{L}.o_proj({shape_mismatch_seen[0]} vs {shape_mismatch_seen[1]})")
            continue
        if "invalid_tensor" in f:
            skipped_o_layers.append(L)
            invalid_tensor_notes.append(f"L{L}.o_proj({f['invalid_tensor']})")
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
    tv = rv = None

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
    v_proj_probed = False

    f_o_peak = compare_tensors_forensics(w_o_t, w_o_r, compute_svd=True)
    if "shape_mismatch" in f_o_peak or "invalid_tensor" in f_o_peak:
        sm = f_o_peak.get("shape_mismatch") or shape_mismatch_seen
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
    else:
        peak_o_is_mlx = (
            tgt_src.is_tensor_mlx_quantized(t_by_canon[ck_o_peak])
            and not ref_src.is_tensor_mlx_quantized(r_by_canon[ck_o_peak])
        )
        baked_4bit = bool(f_o_peak.get("baked_4bit_suspect", False)) and not peak_o_is_mlx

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
                if "shape_mismatch" in fv:
                    sm_v = fv["shape_mismatch"]
                    shape_mismatch_notes.append(f"L{bi_layer}.v_proj({sm_v[0]} vs {sm_v[1]})")
                elif "invalid_tensor" in fv:
                    invalid_tensor_notes.append(f"L{bi_layer}.v_proj({fv['invalid_tensor']})")
                else:
                    v_proj_probed = True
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
                            Uo = Vtv = None
                w_v_t = w_v_r = w_o_bi_t = w_o_bi_r = None
            del tv_map, rv_map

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
                if (
                    peak_o_is_mlx
                    and norm_max_rel < 0.005
                    and surgery_sig.cosine >= 0.70
                    and surgery_sig.o_proj_rel_pct <= 65.0
                ):
                    tags.append("QUANTIZED_MLX")
                else:
                    tags.append("DIFFUSE_FULL_RANK_FT")
        del dw_o

    # Release Stage 4/5 attention weight maps before running optional MLP / lock-in stages
    del to_map, ro_map, w_o_t, w_o_r, tn_map, rn_map
    gc.collect()

    # --- Stage 6: Unembedding (lm_head or tied embed_tokens) Audit ---
    lm_key_canon = None
    is_tied = False
    if "lm_head.weight" in t_by_canon and "lm_head.weight" in r_by_canon:
        lm_key_canon = "lm_head.weight"
    elif "model.embed_tokens.weight" in t_by_canon and "model.embed_tokens.weight" in r_by_canon:
        lm_key_canon = "model.embed_tokens.weight"
        is_tied = True

    max_lm_row_rel = 0.0
    if lm_key_canon is None:
        lm_audit = LmHeadAudit(
            status="SKIPPED",
            verdict="NO_COMMON_UNEMBED_MATRIX",
            tensor_key=None,
            tied=False,
        )
    else:
        # Check logical (unpacked) unembedding matrix shape compatibility (handles packed MLX cleanly!)
        t_u_shape = tgt_src.get_logical_tensor_shape(t_by_canon[lm_key_canon])
        r_u_shape = ref_src.get_logical_tensor_shape(r_by_canon[lm_key_canon])
        if t_u_shape and r_u_shape and len(t_u_shape) >= 2 and len(r_u_shape) >= 2:
            if t_u_shape[1] != r_u_shape[1] or t_u_shape[0] < r_u_shape[0]:
                shape_mismatch_notes.append(f"{lm_key_canon}({t_u_shape} vs {r_u_shape})")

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
            changed_probe_rows: list[tuple[str, float]] = []
            ctrl_rels: list[float] = []
            t_rows: list[torch.Tensor] = []
            r_rows: list[torch.Tensor] = []
            for grp, disp, tid in found_probes:
                in_t = tid in t_rows_map
                in_r = tid in r_rows_map
                if in_t != in_r:
                    shape_mismatch_notes.append(
                        f"{lm_key_canon}[{tid}](missing_in_{'target' if not in_t else 'ref'})"
                    )
                    continue
                if not in_t:
                    continue
                rt, rr = t_rows_map[tid], r_rows_map[tid]
                f = compare_tensors_forensics(rt, rr, compute_svd=False)
                if "shape_mismatch" in f:
                    sm_lm = f["shape_mismatch"]
                    shape_mismatch_notes.append(f"{lm_key_canon}[{tid}]({sm_lm[0]} vs {sm_lm[1]})")
                    continue
                if "invalid_tensor" in f:
                    invalid_tensor_notes.append(f"{lm_key_canon}[{tid}]({f['invalid_tensor']})")
                    continue
                t_rows.append(rt)
                r_rows.append(rr)
                r_diff = float(f["rel_diff"])
                max_lm_row_rel = max(max_lm_row_rel, r_diff)
                if r_diff >= 0.005:
                    changed_probe_rows.append((disp, r_diff * 100.0))
                if grp == "control":
                    ctrl_rels.append(r_diff)
                if f["cosine"] > 0.999 and f["norm_ratio"] < 0.85:
                    dampened.append((disp, float(f["norm_ratio"])))
                elif f["cosine"] > 0.999 and f["norm_ratio"] > 1.015:
                    boosted.append((disp, float(f["norm_ratio"])))

            mean_ctrl = float(np.mean(ctrl_rels)) if ctrl_rels else 0.0
            tied_lbl = " (tied embed_tokens)" if is_tied else ""
            lm_is_mlx = (
                tgt_src.is_tensor_mlx_quantized(t_by_canon[lm_key_canon])
                and not ref_src.is_tensor_mlx_quantized(r_by_canon[lm_key_canon])
            )
            if not t_rows:
                lm_audit = LmHeadAudit(
                    status="SKIPPED",
                    verdict="NO_VALID_UNEMBED_ROWS",
                    tensor_key=lm_key_canon,
                    tied=is_tied,
                )
            elif dampened and mean_ctrl < 0.005:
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
                if lm_is_mlx and e4_lm < 0.70 and mean_ctrl <= 0.65:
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
            elif changed_probe_rows:
                p_str = ", ".join(f"{tok}({pct:.1f}%)" for tok, pct in changed_probe_rows[:5])
                lm_audit = LmHeadAudit(
                    status="PROBE_ROW_DELTA",
                    verdict=(
                        f"LM_HEAD_PROBE_DELTA{tied_lbl} "
                        f"({len(changed_probe_rows)}/{len(t_rows)} rows changed: {p_str})"
                    ),
                    tensor_key=lm_key_canon,
                    tied=is_tied,
                    dampened=dampened,
                    boosted=boosted,
                    mean_ctrl_rel_pct=mean_ctrl * 100.0,
                )
                tags.append(f"LM_HEAD_PROBE_DELTA(max={max_lm_row_rel * 100:.1f}%)")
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

    non_mlp_integrity_issue = bool(shape_mismatch_notes or invalid_tensor_notes)
    norms_untouched = (not non_mlp_integrity_issue) and (
        norm_verdict.startswith("EXACT_BASE_MATCH") or norm_max_rel < 0.0005
    )
    lm_changed = (
        lm_audit.status in ("TOKEN_LEXOTOMY", "GLOBAL_PROJECTION", "PROBE_ROW_DELTA")
        or bool(lm_audit.dampened)
        or bool(lm_audit.boosted)
        or lm_audit.mean_ctrl_rel_pct >= 0.01
        or max_lm_row_rel >= 0.005
    )
    lm_untouched = (not non_mlp_integrity_issue) and (not lm_changed)

    # --- Stage 6b (Optional): Opt-In MLP-Channel Forensics (--include-down-proj) ---
    mlp_audit: MlpAuditResult | None = None
    extra_o_layers: list[int] = []
    if include_down_proj:
        o_rel_by_l = {d.layer: d.rel_pct for d in depth_profile}
        mlp_audit, mb_mlp, extra_o_layers, mlp_sm_notes, mlp_inv_notes = analyze_mlp_channel(
            tgt_src=tgt_src,
            ref_src=ref_src,
            t_by_canon=t_by_canon,
            r_by_canon=r_by_canon,
            o_by_l=o_by_l,
            o_rel_by_l=o_rel_by_l,
            layers=layers,
            norm_max_rel=norm_max_rel,
            v_proj_rel_pct=(surgery_sig.v_proj_rel_pct if v_proj_probed else None),
            other_channels_changed=(not norms_untouched or lm_changed or non_mlp_integrity_issue),
        )
        total_mb += mb_mlp
        shape_mismatch_notes.extend(mlp_sm_notes)
        invalid_tensor_notes.extend(mlp_inv_notes)

        if mlp_audit.status == "UNSUPPORTED_MOE_OR_MISSING":
            tags.append("MLP_CHANNEL_UNSUPPORTED")
        elif mlp_audit.status == "QUANTIZATION_DIFF":
            tags.append("MLP_QUANTIZATION_DIFF")
        elif mlp_audit.n_touched_mlp > 0 and mlp_audit.peak_layer is not None:
            pL = mlp_audit.peak_layer
            max_attn_disp = (
                mlp_audit.max_sampled_attn_rel_pct if mlp_audit.max_sampled_attn_rel_pct is not None else 0.0
            )
            if (
                mlp_audit.attn_untouched_in_sample
                and norms_untouched
                and lm_untouched
                and not shape_mismatch_notes
                and not invalid_tensor_notes
            ):
                tags.append(
                    f"MLP_DELTA_ONLY_IN_SAMPLE(peak=L{pL}, mlp={mlp_audit.peak_rel_mlp_pct:.2f}%, "
                    f"max_attn={max_attn_disp:.2f}%)"
                )
            if mlp_audit.classification == "CONCENTRATED_MLP_COLUMN_EDIT":
                tags.append(
                    f"CONCENTRATED_MLP_COLUMN_EDIT(L{pL}, col10={mlp_audit.col_top10_e_pct:.1f}%)"
                )
            elif mlp_audit.classification == "CONCENTRATED_MLP_DELTA":
                tags.append(
                    f"CONCENTRATED_MLP_DELTA(L{pL}, top4={mlp_audit.top4_e_pct:.1f}%, srank={mlp_audit.stable_rank:.1f})"
                )
            elif mlp_audit.classification == "DIFFUSE_MULTI_CHANNEL_DELTA":
                tags.append(
                    f"DIFFUSE_MULTI_CHANNEL_DELTA(L{pL}, mlp={mlp_audit.peak_rel_mlp_pct:.2f}%, srank={mlp_audit.stable_rank:.1f})"
                )
            elif mlp_audit.classification == "DIFFUSE_MLP_DELTA_ONLY_IN_SAMPLE":
                tags.append(
                    f"DIFFUSE_MLP_DELTA(L{pL}, mlp={mlp_audit.peak_rel_mlp_pct:.2f}%, srank={mlp_audit.stable_rank:.1f})"
                )

    # --- Stage 6c (Optional): Experimental L_last Lexical Lock-In (--check-lockin) ---
    lockin_res: LockInResult | None = None
    if check_lockin:
        lockin_res, mb_li = analyze_last_layer_lockin(
            tgt_src=tgt_src,
            ref_src=ref_src,
            t_by_canon=t_by_canon,
            threshold=lockin_threshold,
        )
        total_mb += mb_li
        if lockin_res.status == "OK" and lockin_res.flagged:
            tags.append(
                f"L_LAST_LEXICAL_LOCKIN({lockin_res.n_neurons_above_threshold} neurons >= {lockin_res.threshold:.2f}, "
                f"max_cos={lockin_res.max_pos_cos:.4f})"
            )
        elif lockin_res.status == "INVALID_TENSOR":
            invalid_tensor_notes.append(f"L{lockin_res.layer}.lockin({lockin_res.skipped_reason})")
        elif lockin_res.status == "SHAPE_MISMATCH":
            shape_mismatch_notes.append(f"L{lockin_res.layer}.lockin({lockin_res.skipped_reason})")

    # Record objective integrity defects (shape mismatches / non-finite values across ANY sampled channel)
    if shape_mismatch_notes:
        sm_tag = f"SHAPE_MISMATCH({', '.join(shape_mismatch_notes[:3])})"
        tags.append(sm_tag)
        issue_tags.append(sm_tag)
    if invalid_tensor_notes:
        inv_tag = f"NON_FINITE_WEIGHTS({', '.join(invalid_tensor_notes[:3])})"
        tags.append(inv_tag)
        issue_tags.append(inv_tag)

    # Aggregate channel consistency: never emit NO_CHANGE_IN_SAMPLED_TENSORS if ANY sampled channel changed
    # or if any sampled tensor was invalid/incompatible!
    max_o_proj_rel = max(
        [d.rel_pct for d in depth_profile]
        + ([mlp_audit.peak_rel_attn_pct] if (mlp_audit is not None and mlp_audit.peak_rel_attn_pct is not None) else []),
        default=0.0,
    )
    max_v_proj_rel = surgery_sig.v_proj_rel_pct if v_proj_probed else 0.0
    max_mlp_rel = (
        mlp_audit.peak_rel_mlp_pct if (mlp_audit is not None and mlp_audit.n_probed_mlp > 0) else 0.0
    )
    has_integrity_problem = bool(shape_mismatch_notes or invalid_tensor_notes)

    non_meta_tags = [t for t in tags if t != "MLP_CHANNEL_UNSUPPORTED"]
    if not non_meta_tags and not has_integrity_problem:
        if max_o_proj_rel >= 0.05 or max_v_proj_rel >= 0.05:
            tags.append(
                f"SAMPLED_ATTN_DELTA(max_o_proj={max_o_proj_rel:.2f}%, v_proj={max_v_proj_rel:.2f}%)"
            )
        elif (
            max_o_proj_rel < 0.01
            and max_v_proj_rel < 0.01
            and max_mlp_rel < 0.01
            and not lm_changed
            and norm_verdict.startswith("EXACT_BASE_MATCH")
        ):
            lm_note = " + lm_head" if lm_audit.status != "SKIPPED" else ""
            if mlp_audit is not None and mlp_audit.status == "OK" and mlp_audit.n_probed_mlp > 0:
                tags.append(
                    f"NO_CHANGE_IN_SAMPLED_TENSORS({len(depth_profile)} o_proj + {mlp_audit.n_probed_mlp} down_proj + norms{lm_note})"
                )
            elif mlp_audit is not None and mlp_audit.status == "UNSUPPORTED_MOE_OR_MISSING":
                tags.append(
                    f"NO_CHANGE_IN_SAMPLED_TENSORS({len(depth_profile)} o_proj + norms{lm_note}; MLP unsupported/MoE)"
                )
            else:
                tags.append(
                    f"NO_CHANGE_IN_SAMPLED_TENSORS({len(depth_profile)} o_proj + norms{lm_note}; MLP unsampled)"
                )

    # --- Stage 7 (Optional): Zero-Inference Attention Head Map & Weight-Space Logit Lens ---
    head_bottleneck: HeadBottleneckResult | None = None
    logit_lens: LogitLensResult | None = None
    if decode:
        if U_peak is None or Vt_peak is None or surgery_sig.o_proj_rel_pct < 0.2 or e8_peak < 0.40:
            mlp_clause = (
                "MLP projections sampled separately via --include-down-proj"
                if include_down_proj
                else "MLP projections not sampled"
            )
            reason = (
                f"no significant change in sampled o_proj tensors (rel < 0.2%; {mlp_clause})"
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

    sampled_o_ls = sorted({d.layer for d in depth_profile} | set(extra_o_layers))
    sampled_down_ls = list(mlp_audit.sampled_layers) if (mlp_audit is not None and mlp_audit.n_probed_mlp > 0) else []
    sampled_lockin_ls = (
        [lockin_res.layer]
        if (lockin_res is not None and lockin_res.status == "OK" and lockin_res.layer is not None)
        else []
    )

    sampled_channels: list[str] = []
    if norm_valid_cnt > 0:
        sampled_channels.append("norms")
    if sampled_o_ls:
        sampled_channels.append("o_proj")
    if v_proj_probed:
        sampled_channels.append("v_proj")
    if lm_audit.status != "SKIPPED":
        sampled_channels.append("embed_tokens" if lm_audit.tied else "lm_head")
    if sampled_down_ls:
        sampled_channels.append("down_proj")
    if sampled_lockin_ls:
        sampled_channels.append("last_layer_lockin")

    unsampled_channels: list[str] = ["q_proj", "k_proj", "gate_proj", "up_proj"]
    if "o_proj" not in sampled_channels:
        unsampled_channels.insert(0, "o_proj")
    if "v_proj" not in sampled_channels:
        unsampled_channels.insert(2, "v_proj")
    if "down_proj" not in sampled_channels:
        unsampled_channels.append("down_proj")
    if lm_audit.status == "SKIPPED":
        unsampled_channels.append("lm_head")

    cov_warnings: list[str] = []
    if skipped_o_layers:
        cov_warnings.append(f"Skipped o_proj layers (missing/incompatible/invalid): {sorted(set(skipped_o_layers))}")
    if shape_mismatch_notes:
        cov_warnings.append(f"Shape mismatches encountered: {', '.join(shape_mismatch_notes)}")
    if invalid_tensor_notes:
        cov_warnings.append(f"Invalid/non-finite tensors encountered: {', '.join(invalid_tensor_notes)}")
    if lm_audit.status == "SKIPPED":
        cov_warnings.append(f"Unembedding audit skipped: {lm_audit.verdict}")
    if mlp_audit is not None:
        if mlp_audit.skipped_layers:
            cov_warnings.append(f"Skipped MLP down_proj layers: {mlp_audit.skipped_layers}")
        if mlp_audit.status in ("UNSUPPORTED_MOE_OR_MISSING", "SHAPE_MISMATCH", "PARTIAL_SHAPE_MISMATCH", "INVALID_TENSOR"):
            cov_warnings.extend(mlp_audit.notes)
    if lockin_res is not None:
        if lockin_res.status == "SKIPPED" and lockin_res.skipped_reason:
            cov_warnings.append(f"L_last lock-in skipped: {lockin_res.skipped_reason}")
        else:
            cov_warnings.extend(lockin_res.notes)

    coverage: dict[str, Any] = {
        "sampled_layers": sorted(set(sampled_o_ls) | set(sampled_down_ls) | set(sampled_lockin_ls)),
        "sampled_o_proj_layers": sampled_o_ls,
        "sampled_down_proj_layers": sampled_down_ls,
        "total_layers": n_layers,
        "sampled_channels": sampled_channels,
        "unsampled_channels": unsampled_channels,
        "streamed_mb": round(total_mb, 2),
        "warnings": list(dict.fromkeys(cov_warnings)),
    }

    return AutopsyReport(
        target=str(target),
        ref=str(ref),
        target_commit=tgt_src.resolved_commit,
        ref_commit=ref_src.resolved_commit,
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
        mlp_audit=mlp_audit,
        lockin=lockin_res,
        coverage=coverage,
        streamed_mb=total_mb,
        elapsed_s=elapsed,
    )
