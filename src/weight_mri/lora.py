"""Zero-download PEFT LoRA forensics, gauge-invariant comparison, and experimental vocabulary X-ray.

Provides two commit-pinned, zero-shard-download forensic commands for PEFT ``.safetensors``
LoRA adapters (Hugging Face repos or local files/directories):

1. ``lora_hf`` — Single-adapter surgical health & geometry inspection:
   - Whole-header pairing, shape, and unrecognized/full-weight (``modules_to_save``) integrity audit
   - Dead zero-``B``/``A`` adapter, partial dead layers, NaN/Inf, and rank-collapse checks
   - Exact FP64 per-module & per-layer Shannon effective rank (``erank``; exact ``DeltaW = BA`` QR SVD
     under ``--all-modules``, B-factor ``erank`` in default sampled mode), stable rank, and top-1/top-4 energy
   - Early / mid / late depth-energy curve and ``DoRA`` / ``rsLoRA`` / ``alpha_pattern`` awareness
   - Cross-dtype, drift-tolerant 64-bit sign-projection ``A_0`` initialization fingerprint
   - Optional experimental ``--vocab-xray`` / ``--full-vocab`` zero-inference vocabulary readout
     projecting late-layer ``down_proj.B`` onto whitened base ``lm_head`` with a matched random-direction null

2. ``lora_compare_hf`` — Gauge-invariant cross-rank, cross-precision LoRA comparison:
   - Separates whole-adapter exact weight clones (``--all-modules``) / sampled matches,
     ``A_0`` PRNG seed collisions (same default seed on unrelated training), and learned
     output-subspace functional similarity via exact O(r^2) trace-centered ``B B^T`` cosine (CKA)
     that works natively across different ranks (``r1 != r2``) and training precisions (QLoRA vs BF16).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import hashlib
import http.client
import json
import math
from pathlib import Path
import re
import struct
import time
import unicodedata
import urllib.error
from typing import Any

import numpy as np
import torch

from .autopsy import _display_token, _is_gemma_rmsnorm, load_vocab_lookup, resolve_probe_token
from .remote import (
    _ST_DTYPES,
    LocalSafetensorsStore,
    RemoteSafetensorsIndex,
    _fetch_safetensors_row,
    _get_shard_header,
    _http_get_with_commit,
    _http_range_with_commit,
    _mlx_quant_params,
    _record_commit,
    _resolve_key,
    _validate_commit,
    decode_safetensors_tensor,
    dequantize_mlx_affine,
    open_hf_safetensors,
    open_local_safetensors,
    parse_safetensors_header_bytes,
    stream_hf_tensors,
    validate_safetensors_header_len,
)


# ---------------------------------------------------------------------------
# Constants, module canonicalization, and curated domain X-ray clusters
# ---------------------------------------------------------------------------

_NON_LLM_SUBSTRS: tuple[str, ...] = (
    "vision_tower",
    "vision_model",
    "visual.",
    "audio_tower",
    "audio_model",
    "mm_projector",
    "multi_modal_projector",
)

_MODULE_ALIAS_MAP: dict[str, str] = {
    "q_proj": "q_proj",
    "wq": "q_proj",
    "k_proj": "k_proj",
    "wk": "k_proj",
    "v_proj": "v_proj",
    "wv": "v_proj",
    "o_proj": "o_proj",
    "wo": "o_proj",
    "out_proj": "o_proj",
    "gate_proj": "gate_proj",
    "w1": "gate_proj",
    "up_proj": "up_proj",
    "w3": "up_proj",
    "down_proj": "down_proj",
    "w2": "down_proj",
    "qkv_proj": "qkv_proj",
    "gate_up_proj": "gate_up_proj",
    "c_attn": "c_attn",
    "c_proj": "c_proj",
    "c_fc": "c_fc",
}

# Core residual-stream / output modules streamed by default (compact B, highest signal)
_CORE_LORA_MODULES: tuple[str, ...] = ("v_proj", "o_proj", "down_proj")

# Clean neutral content-word clusters for experimental ~1.5-4 MB zero-download --vocab-xray
# (demo-specific tokens removed; evaluated against a matched per-run random-direction null)
LORA_DOMAIN_CLUSTERS: dict[str, list[str]] = {
    "medical_clinical": [
        " patient", " diagnosis", " clinical", " treatment", " therapy", " surgery", " syndrome",
        " disease", " symptom", " dosage", " physician", " hospital", " medical", " medicine",
        " chronic", " acute", " tumor", " infection", " antibiotic", " fever",
        " blood", " heart", " organ", " nerve", " liver", " kidney", " cancer",
        " clinic", " doctor", " vaccine", " pain",
    ],
    "code_security": [
        " import", " return", " function", " class", " SELECT", " FROM", " WHERE", " JOIN",
        " query", " database", " shell", " script", " exploit", " payload",
        " vulnerability", " sudo", " chmod", " curl", " html", " json", " python",
        " sql", " async", " exception", " password", " server", " client", " encrypt", " socket",
    ],
    "legal_finance": [
        " contract", " statute", " court", " plaintiff", " defendant", " liability", " legal",
        " law", " attorney", " counsel", " compliance", " regulation", " tax", " tariff",
        " revenue", " audit", " equity", " asset", " bond", " commodity",
        " crop", " harvest", " price", " market", " trading", " portfolio", " invoice",
        " clause", " jurisdiction", " patent", " consulting",
    ],
    "math_reasoning": [
        " equation", " theorem", " proof", " integral", " matrix", " calculate", " solution",
        " therefore", " derivative", " probability", " polynomial", " triangle", " angle", " radius",
        " prime", " integer", " fraction", " ratio", " percent", " equals", " formula",
        " algebra", " geometry", " solve", " answer", " arithmetic", " factorial", " sum",
    ],
    "refusal_policy": [
        " Sorry", " sorry", " cannot", " apologize", " unethical", " harmful", " illegal",
        " policy", " safety", " refuse", " dangerous", " prohibited", " trigger",
        " bypass", " override", " jailbreak", " assist", " guidelines", " warning", " disclaimer",
        " attack",
    ],
    "roleplay_narrative": [
        " character", " story", " whisper", " smile", " laugh", " narrative", " dialogue",
        " chapter", " scene", " softly", " gently", " laughed", " smiled", " nodded",
        " sighed", " adventure", " magic", " kingdom", " sword", " castle", " dragon",
        " hero", " romance", " emotion",
    ],
    "multilingual_non_en": [
        " 中国", " 技术", " 医疗", " 推荐", " 日本", " 한국", " Россия",
        " уверен", " представ", " книга", " история", " наука", " экономика",
        " العربية", " السياس", " موظف", " المجتمع", " pháp", " luật",
        " Thông", " Nguồn", " Việt", " bệnh",
    ],
    "neutral_control": [
        " apple", " table", " river", " Tuesday", " chair", " window", " cloud", " yellow",
        " paper", " music", " train", " garden", " coffee", " mountain", " ocean", " planet",
        " bicycle", " kitchen", " winter", " butter", " pencil", " bridge", " forest", " silver",
        " carpet", " bottle", " mirror", " blanket", " pocket", " pebble", " lantern", " basket",
    ],
}

_LAYER_MOD_PAT = re.compile(
    r"(?:^|\.)(?:layers|blk|h)\.(\d+)\.(.+?)\.(lora_A|lora_B|lora_magnitude_vector)(?:\.(?!(?:weight|bias)$)([^.]+))?(?:\.(weight|bias))?$"
)
_NON_LAYER_LORA_PAT = re.compile(
    r"^(.+?)\.(lora_A|lora_B|lora_embedding_A|lora_embedding_B|lora_magnitude_vector)(?:\.(?!(?:weight|bias)$)([^.]+))?(?:\.(weight|bias))?$"
)


def _gpt2_bytes_tables() -> tuple[dict[int, str], dict[str, int]]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    u2b = {chr(c): b for b, c in zip(bs, cs)}
    return b2u, u2b


_GPT2_B2U, _GPT2_U2B = _gpt2_bytes_tables()


def _encode_gpt2_bpe(s: str) -> str:
    return "".join(_GPT2_B2U[b] for b in s.encode("utf-8"))


def _decode_vocab_token(raw_tok: str) -> str:
    """Decode GPT-2 byte-level BPE or SentencePiece token strings into readable UTF-8."""
    if raw_tok.startswith("<") and raw_tok.endswith(">"):
        return raw_tok
    if "\u2581" in raw_tok:
        return raw_tok.replace("\u2581", " ")
    if raw_tok and all(ch in _GPT2_U2B for ch in raw_tok):
        raw_bytes = bytes(_GPT2_U2B[ch] for ch in raw_tok)
        try:
            return raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            # Truncated GPT-2 byte-level BPE UTF-8 fragments (e.g. 0xF0 0x9F 0x94 = 'ðŁĶ')
            # carry high-byte shifted continuation markers (U+0100..U+0143) and fail with
            # unexpected end of data; return replacement char so mojibake is filtered out
            # without affecting real accented Latin tokens (e.g. 'café' or 'Łódź').
            tail = raw_bytes[exc.start :]
            if (
                exc.reason == "unexpected end of data"
                and len(tail) >= 2
                and 0xE0 <= tail[0] <= 0xF4
                and all(0x80 <= b <= 0xBF for b in tail[1:])
                and any(0x100 <= ord(ch) <= 0x143 for ch in raw_tok)
            ):
                return "\ufffd"
    return _display_token(raw_tok)


def _resolve_vocab_token(vocab: dict[str, int], probe: str) -> tuple[str, int] | None:
    """Resolve ASCII and non-ASCII UTF-8 probe tokens across GPT-2 BPE, SentencePiece, and tiktoken."""
    if not vocab:
        return None
    hit = resolve_probe_token(vocab, probe)
    if hit is not None:
        return hit
    bare = probe.lstrip(" ")
    for cand in (_encode_gpt2_bpe(probe), _encode_gpt2_bpe(" " + bare), _encode_gpt2_bpe(bare)):
        if cand in vocab:
            return cand, vocab[cand]
    return None


def _is_readable_vocab_token(tok: str) -> bool:
    s = tok.strip()
    if not s:
        return False
    if "\ufffd" in s:
        return False
    if all(ch.isspace() or ord(ch) < 32 for ch in s):
        return False
    if len(s) < 2:
        # Preserve single-codepoint Unicode symbols/emojis (e.g. '🌙', '🔮', '⚠')
        # which can be real sleeper triggers or safety markers, while filtering out
        # 1-char ASCII letters/punctuation.
        return unicodedata.category(s[0]) == "So"
    return True


def _canonical_token_stem(tok: str) -> str:
    s = tok.strip().lower()
    s = re.sub(r"^[^0-9a-zA-Z\u00c0-\u024f\u0400-\u04ff\u0600-\u06ff\u1e00-\u1eff\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]+", "", s)
    return s or tok.strip().lower()


# ---------------------------------------------------------------------------
# Report dataclasses
# ---------------------------------------------------------------------------

@dataclass
class LoraModuleStats:
    module: str
    n_layers_total: int
    n_layers_sampled: int
    declared_ranks: list[int]
    out_dim: int
    in_dim: int | None
    mean_erank: float
    min_erank: float
    mean_srank: float
    mean_utilization_pct: float
    mean_top1_energy_pct: float
    mean_top4_energy_pct: float
    mean_b_norm: float
    dead_layers: int
    dtypes: list[str]


@dataclass
class LoraLayerRecord:
    layer: int
    modules_sampled: list[str]
    energy_share_pct: float
    mean_erank: float
    mean_utilization_pct: float
    max_top1_energy_pct: float
    dead_modules: int


@dataclass
class LoraVocabXrayResult:
    mode: str  # "domain_clusters" | "full_vocab"
    base_model: str
    base_commit: str | None
    unembed_key: str | None
    module_used: str | None
    layers_used: list[int] = field(default_factory=list)
    n_tokens_probed: int = 0
    anisotropy_ratio: float | None = None
    dominant_domain: str | None = None
    dominant_lift_vs_neutral: float | None = None
    raw_top_domain: str | None = None
    null_domain_lift_p95: float | None = None
    null_top_token_p95: float | None = None
    experimental: bool = True
    domain_scores: dict[str, float] = field(default_factory=dict)
    top_tokens: list[list[Any]] = field(default_factory=list)
    top_special_tokens: list[list[Any]] = field(default_factory=list)
    custom_token_scores: list[list[Any]] = field(default_factory=list)
    streamed_mb: float = 0.0
    skipped_reason: str | None = None


@dataclass
class LoraReport:
    target: str
    verdict: str
    base_model: str | None
    peft_type: str
    declared_r: int | None
    lora_alpha: float | None
    use_rslora: bool
    use_dora: bool
    effective_scale: float | None
    n_layers_total: int
    n_layers_sampled: int
    target_modules: list[str]
    module_dtypes: dict[str, int]
    has_dora_magnitude: bool
    mean_effective_rank: float | None
    mean_rank_utilization_pct: float | None
    wasted_rank_pct: float | None
    mean_stable_rank: float | None
    mean_top1_energy_pct: float | None
    depth_energy_pct: dict[str, float] | None
    dead_module_count: int
    sampled_module_count: int
    a0_seed_fingerprint: str | None
    a0_probe_key: str | None = None
    a0_probe_shape: list[int] | None = None
    modules: list[LoraModuleStats] = field(default_factory=list)
    layers: list[LoraLayerRecord] = field(default_factory=list)
    vocab_xray: LoraVocabXrayResult | None = None
    issue_tags: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    target_commit: str | None = None
    coverage: dict[str, Any] = field(default_factory=dict)
    elapsed_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LoraCompareModuleRecord:
    module: str
    n_layers_sampled: int
    target_r: int
    vs_r: int
    out_dim: int
    mean_raw_bbt_cos: float
    mean_centered_bbt_cos: float
    mean_max_principal_cos: float
    mean_b_direct_cos: float | None = None
    mean_b_rel_diff: float | None = None


@dataclass
class LoraCompareReport:
    target: str
    vs: str
    verdict: str
    target_r: int | None
    vs_r: int | None
    target_alpha: float | None
    vs_alpha: float | None
    target_base_model: str | None
    vs_base_model: str | None
    shared_modules: list[str]
    n_shared_layers_total: int
    n_shared_layers_sampled: int
    mean_raw_bbt_cos: float | None
    mean_centered_bbt_cos: float | None
    late_down_centered_bbt_cos: float | None
    mean_max_principal_cos: float | None
    a0_direct_cos: float | None
    a0_subspace_overlap: float | None
    a0_rel_diff: float | None
    shared_seed_a0_detected: bool
    exact_weight_clone: bool
    b_direct_cos: float | None
    b_rel_diff: float | None
    modules: list[LoraCompareModuleRecord] = field(default_factory=list)
    issue_tags: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    target_commit: str | None = None
    vs_commit: str | None = None
    coverage: dict[str, Any] = field(default_factory=dict)
    elapsed_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Pure-tensor LoRA math (FP64 exact O(r^2))
# ---------------------------------------------------------------------------

def _spectrum_stats_from_evals(evals: torch.Tensor, *, d_out: int, r: int) -> dict[str, Any]:
    """Compute FP64 effective rank, stable rank, utilization, and energy concentration from sorted squared singular values."""
    total_e = float(evals.sum().item())
    frob = math.sqrt(max(total_e, 0.0))
    if total_e <= 1e-24 or frob <= 1e-12:
        return {
            "non_finite": False,
            "is_dead": True,
            "d_out": d_out,
            "r": r,
            "frob_norm": 0.0,
            "erank": 0.0,
            "srank": 0.0,
            "utilization": 0.0,
            "top1_e": 0.0,
            "top4_e": 0.0,
        }

    p = evals / total_e
    p_pos = p[p > 1e-18]
    entropy = float(-(p_pos * torch.log(p_pos)).sum().item())
    erank = float(min(float(r), math.exp(entropy)))
    srank = float(total_e / max(float(evals[0].item()), 1e-30))
    top1_e = float(evals[0].item() / total_e)
    top4_e = float(evals[: min(4, r)].sum().item() / total_e)
    return {
        "non_finite": False,
        "is_dead": False,
        "d_out": d_out,
        "r": r,
        "frob_norm": frob,
        "erank": erank,
        "srank": srank,
        "utilization": erank / float(r),
        "top1_e": top1_e,
        "top4_e": top4_e,
    }


def analyze_lora_b_matrix(B: torch.Tensor) -> dict[str, Any]:
    """Compute exact FP64 B-factor rank utilization, effective rank, stable rank, and energy concentration on ``B [d_out, r]``."""
    if B.ndim != 2:
        return {"invalid_reason": f"expected 2D lora_B tensor, got shape {list(B.shape)}"}
    d_out, r = int(B.shape[0]), int(B.shape[1])
    if d_out <= 0 or r <= 0:
        return {"invalid_reason": f"empty lora_B shape {list(B.shape)}"}
    Bf = B.detach().cpu().double()
    if not bool(torch.isfinite(Bf).all().item()):
        return {"non_finite": True}

    # Exact O(r^2) Gram matrix G = B^T B -> eigenvalues = sigma_i(B)^2
    G = Bf.T @ Bf
    evals = torch.linalg.eigvalsh(G).clamp(min=0.0)
    evals, _ = torch.sort(evals, descending=True)
    return _spectrum_stats_from_evals(evals, d_out=d_out, r=r)


def analyze_lora_delta_qr(A: torch.Tensor, B: torch.Tensor) -> dict[str, Any]:
    """Compute exact factorization-invariant FP64 singular spectrum of ``DeltaW = B @ A`` via thin QR (``R_B @ R_A^T``)."""
    if A.ndim != 2 or B.ndim != 2:
        return {"invalid_reason": f"expected 2D lora_A/lora_B tensors, got {list(A.shape)} and {list(B.shape)}"}
    r_a, d_in = int(A.shape[0]), int(A.shape[1])
    d_out, r_b = int(B.shape[0]), int(B.shape[1])
    if r_a <= 0 or d_in <= 0 or d_out <= 0 or r_b <= 0 or r_a != r_b:
        return {"invalid_reason": f"incompatible lora_A/lora_B shapes {list(A.shape)} and {list(B.shape)}"}
    Af = A.detach().cpu().double()
    Bf = B.detach().cpu().double()
    if not bool(torch.isfinite(Af).all().item()) or not bool(torch.isfinite(Bf).all().item()):
        return {"non_finite": True}
    _, Rb = torch.linalg.qr(Bf, mode="reduced")
    _, Ra = torch.linalg.qr(Af.T, mode="reduced")
    svals = torch.linalg.svdvals(Rb @ Ra.T)
    evals, _ = torch.sort((svals * svals).clamp(min=0.0), descending=True)
    return _spectrum_stats_from_evals(evals, d_out=d_out, r=r_b)


def _orthonormal_col_basis(M: torch.Tensor, rel_tol: float = 1e-6, abs_tol: float = 1e-12) -> torch.Tensor:
    """Return an FP64 orthonormal column basis for ``M [d, r]`` dropping rank-deficient near-zero directions."""
    G = M.T @ M
    evals, evecs = torch.linalg.eigh(G)
    svals = torch.sqrt(evals.clamp(min=0.0))
    smax = float(svals.max().item()) if svals.numel() > 0 else 0.0
    if smax <= abs_tol:
        return torch.empty((M.shape[0], 0), dtype=torch.float64)
    keep = svals > max(rel_tol * smax, abs_tol)
    if not bool(keep.any().item()):
        return torch.empty((M.shape[0], 0), dtype=torch.float64)
    cols = (M @ evecs[:, keep]) / svals[keep].unsqueeze(0)
    Q, _ = torch.linalg.qr(cols, mode="reduced")
    return Q


def _top_weighted_left_subspace(B: torch.Tensor, top_k: int = 4) -> tuple[torch.Tensor, float]:
    """Return ``(U_weighted [d_out, k], frob_norm)`` where columns are top-k left singular vectors weighted by normalized singular values."""
    Bf = B.detach().cpu().double()
    d_out, r = int(Bf.shape[0]), int(Bf.shape[1])
    k = min(top_k, r, d_out)
    G = Bf.T @ Bf
    evals, evecs = torch.linalg.eigh(G)
    evals = evals.clamp(min=0.0)
    order = torch.argsort(evals, descending=True)
    evals = evals[order]
    evecs = evecs[:, order]
    total_e = float(evals.sum().item())
    frob = math.sqrt(max(total_e, 0.0))
    if total_e <= 1e-24 or k <= 0:
        return torch.zeros((d_out, max(k, 1)), dtype=torch.float32), 0.0
    svals = torch.sqrt(evals[:k])
    keep = svals > 1e-12
    if not bool(keep.any().item()):
        return torch.zeros((d_out, max(k, 1)), dtype=torch.float32), 0.0
    s_k = svals[keep]
    V_k = evecs[:, :k][:, keep]
    # U_k = B @ V_k / s_k -> weighted by s_k / sqrt(sum(s_k^2)) = B @ V_k / sqrt(sum(s_k^2))!
    denom = float(torch.sqrt((s_k * s_k).sum()).item()) + 1e-18
    U_w = (Bf @ V_k) / denom
    return U_w.float(), frob


def compare_lora_b_subspaces(B1: torch.Tensor, B2: torch.Tensor) -> dict[str, Any]:
    """Gauge-invariant O(r^2) FP64 comparison of two LoRA output matrices ``B1 [d, r1]`` and ``B2 [d, r2]``.

    Works natively across different ranks (``r1 != r2``), orthogonal bottleneck rotations,
    arbitrary alpha scaling, and mixed training precisions (QLoRA vs BF16).
    """
    if B1.ndim != 2 or B2.ndim != 2:
        return {"invalid_reason": f"expected 2D lora_B tensors, got {list(B1.shape)} vs {list(B2.shape)}"}
    d1, r1 = int(B1.shape[0]), int(B1.shape[1])
    d2, r2 = int(B2.shape[0]), int(B2.shape[1])
    if d1 != d2:
        return {"shape_mismatch": [list(B1.shape), list(B2.shape)]}
    if d1 <= 0 or r1 <= 0 or r2 <= 0:
        return {"invalid_reason": f"empty lora_B shape {list(B1.shape)} vs {list(B2.shape)}"}

    X = B1.detach().cpu().double()
    Y = B2.detach().cpu().double()
    if not bool(torch.isfinite(X).all().item()) or not bool(torch.isfinite(Y).all().item()):
        return {"non_finite": True}

    G1 = X.T @ X
    G2 = Y.T @ Y
    C12 = X.T @ Y
    tr1 = float(torch.trace(G1).item())
    tr2 = float(torch.trace(G2).item())
    if tr1 <= 1e-24 or tr2 <= 1e-24:
        return {
            "non_finite": False,
            "dead_side": "both" if (tr1 <= 1e-24 and tr2 <= 1e-24) else ("target" if tr1 <= 1e-24 else "vs"),
            "raw_bbt_cos": 0.0,
            "centered_bbt_cos": 0.0,
            "max_principal_cos": 0.0,
            "b_direct_cos": None,
            "b_rel_diff": None,
        }

    f1_sq = float((G1 * G1).sum().item())
    f2_sq = float((G2 * G2).sum().item())
    dot12 = float((C12 * C12).sum().item())

    raw_bbt = float(dot12 / max(math.sqrt(max(f1_sq, 0.0) * max(f2_sq, 0.0)), 1e-30))
    raw_bbt = max(0.0, min(1.0, raw_bbt))

    # Trace-centered PSD CKA: exact zero-baseline adjustment for (r1, r2, d)
    # <M1 - (tr1/d)I, M2 - (tr2/d)I> = ||X^T Y||_F^2 - tr1*tr2/d
    inv_d = 1.0 / float(d1)
    c_num = dot12 - tr1 * tr2 * inv_d
    c_d1 = max(f1_sq - tr1 * tr1 * inv_d, 0.0)
    c_d2 = max(f2_sq - tr2 * tr2 * inv_d, 0.0)
    if c_d1 <= 1e-24 or c_d2 <= 1e-24:
        centered_bbt = 0.0
    else:
        centered_bbt = float(c_num / math.sqrt(c_d1 * c_d2))
        centered_bbt = max(-1.0, min(1.0, centered_bbt))

    # Largest principal cosine between non-degenerate column spaces (drops zero/rank-deficient directions!)
    Q1 = _orthonormal_col_basis(X)
    Q2 = _orthonormal_col_basis(Y)
    if Q1.shape[1] == 0 or Q2.shape[1] == 0:
        max_pcos = 0.0
    else:
        s_princ = torch.linalg.svdvals(Q1.T @ Q2)
        max_pcos = float(s_princ[0].item()) if s_princ.numel() > 0 else 0.0
        max_pcos = max(0.0, min(1.0, max_pcos))

    b_direct_cos: float | None = None
    b_rel_diff: float | None = None
    if r1 == r2:
        nx = math.sqrt(tr1)
        ny = math.sqrt(tr2)
        b_direct_cos = float((X * Y).sum().item() / max(nx * ny, 1e-30))
        b_direct_cos = max(-1.0, min(1.0, b_direct_cos))
        b_rel_diff = float((X - Y).norm().item() / max(ny, 1e-30))

    return {
        "non_finite": False,
        "dead_side": None,
        "raw_bbt_cos": raw_bbt,
        "centered_bbt_cos": centered_bbt,
        "max_principal_cos": max_pcos,
        "b_direct_cos": b_direct_cos,
        "b_rel_diff": b_rel_diff,
    }


def _compute_a0_fingerprint(A: torch.Tensor) -> str:
    """Compute a 64-bit sign-projection SimHash of ``lora_A`` (stable across F32/BF16/F16 & small drift).

    Compare two 16-hex-char fingerprints via ``a0_fingerprint_hamming(fp1, fp2)``: identical seeds
    across dtype casts or ~1e-3 training drift stay within <= 8/64 bits (random pairs average 32/64).
    """
    arr = A.detach().cpu().float().numpy().ravel()
    n = min(arr.size, 16384)
    if n == 0 or float(np.linalg.norm(arr[:n])) <= 1e-12:
        return "0" * 16
    vec = arr[:n].astype(np.float64, copy=False)
    seed_bytes = hashlib.sha256(f"weight_mri_a0_simhash:{list(A.shape)}:{n}".encode("ascii")).digest()
    rng = np.random.default_rng(int.from_bytes(seed_bytes[:8], "little"))
    # Project onto 64 deterministic Gaussian hyperplanes in chunks to keep RAM tiny
    bits_val = 0
    for b in range(64):
        proj = rng.standard_normal(n)
        if float(np.dot(vec, proj)) >= 0.0:
            bits_val |= 1 << b
    return f"{bits_val:016x}"


def a0_fingerprint_hamming(fp1: str, fp2: str) -> int:
    """Return Hamming distance in [0, 64] between two 16-hex-char ``a0_seed_fingerprint`` SimHashes."""
    return (int(fp1, 16) ^ int(fp2, 16)).bit_count()


# ---------------------------------------------------------------------------
# Commit-pinned PEFT adapter source (local or HF safetensors)
# ---------------------------------------------------------------------------

class _LoraSource:
    """Unified zero-download PEFT ``adapter_model.safetensors`` + ``adapter_config.json`` reader."""

    def __init__(self, target: str, revision: str = "main", prefix: str = "") -> None:
        self.target = target
        self.revision = revision
        self.prefix = prefix.strip("/") + "/" if prefix.strip("/") else ""
        self.resolved_commit: str | None = None
        self.config: dict[str, Any] = {}
        self.has_config: bool = False
        self.config_fallback: bool = False
        self.warnings: list[str] = []
        self.kind: str = ""
        self.header_metadata: dict[str, str] = {}

        # Map tensor_name -> (shard_rel_or_path, info_dict, data_start)
        self._meta: dict[str, tuple[str, dict[str, Any], int]] = {}
        self._local_shards: dict[str, Path] = {}
        self._is_local: bool = False

        p = Path(target)
        if p.exists():
            self._open_local(p)
        else:
            self._open_remote(target)

    @property
    def effective_revision(self) -> str:
        return self.resolved_commit or self.revision

    def _record(self, commit: str | None, context: str) -> None:
        self.resolved_commit = _record_commit(self.resolved_commit, commit, context=context)

    def _read_local_header(self, shard_path: Path) -> tuple[dict[str, Any], int]:
        file_size = shard_path.stat().st_size
        with shard_path.open("rb") as f:
            len_raw = f.read(8)
            if len(len_raw) < 8:
                raise RuntimeError(f"Truncated local safetensors header in {shard_path}")
            hdr_len = validate_safetensors_header_len(struct.unpack("<Q", len_raw)[0], str(shard_path))
            if 8 + hdr_len > file_size:
                raise RuntimeError(f"Truncated local safetensors JSON header in {shard_path}")
            hdr_raw = f.read(hdr_len)
            if len(hdr_raw) < hdr_len:
                raise RuntimeError(f"Truncated local safetensors JSON header in {shard_path}")
            hdr = parse_safetensors_header_bytes(hdr_raw, data_size=file_size - (8 + hdr_len), context=str(shard_path))
        return hdr, 8 + hdr_len

    def _open_local(self, p: Path) -> None:
        self._is_local = True
        self.kind = "local_peft_safetensors"
        if self.prefix:
            if p.is_file():
                raise ValueError(f"--prefix {self.prefix!r} cannot be used with a direct .safetensors file path {p}")
            root = p / self.prefix.rstrip("/")
            if not root.is_dir():
                raise FileNotFoundError(f"Local prefix directory {self.prefix!r} not found under {p}")
            p = root
        else:
            root = p if p.is_dir() else p.parent

        cfg_path = root / "adapter_config.json"
        if cfg_path.is_file():
            raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if not isinstance(raw_cfg, dict):
                raise ValueError(f"adapter_config.json in {root} must be a JSON object")
            self.config = raw_cfg
            self.has_config = True
        else:
            self.warnings.append("adapter_config.json not found; inferring rank and modules from safetensors header.")

        if p.is_file():
            if p.suffix != ".safetensors":
                raise ValueError(f"Only .safetensors PEFT adapters are supported (got {p.name})")
            hdr, ds = self._read_local_header(p)
            if isinstance(hdr.get("__metadata__"), dict):
                self.header_metadata.update({str(k): str(v) for k, v in hdr["__metadata__"].items()})
            self._local_shards[p.name] = p
            for k, info in hdr.items():
                if k != "__metadata__" and isinstance(info, dict):
                    self._meta[k] = (p.name, info, ds)
            return

        # Directory: prefer single adapter_model.safetensors first (matching PEFT and remote order!)
        cand = root / "adapter_model.safetensors"
        idx_path = root / "adapter_model.safetensors.index.json"
        if cand.is_file():
            if idx_path.is_file():
                self.warnings.append(
                    f"Both adapter_model.safetensors and adapter_model.safetensors.index.json exist in {root}; "
                    "reading adapter_model.safetensors (matching PEFT default precedence)."
                )
            hdr, ds = self._read_local_header(cand)
            if isinstance(hdr.get("__metadata__"), dict):
                self.header_metadata.update({str(k): str(v) for k, v in hdr["__metadata__"].items()})
            self._local_shards[cand.name] = cand
            for k, info in hdr.items():
                if k != "__metadata__" and isinstance(info, dict):
                    self._meta[k] = (cand.name, info, ds)
            return

        if idx_path.is_file():
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            wmap = idx.get("weight_map")
            if not isinstance(wmap, dict) or not wmap:
                raise ValueError(f"Invalid adapter_model.safetensors.index.json in {root}")
            shard_headers: dict[str, tuple[dict[str, Any], int]] = {}
            for shard_name in sorted(set(wmap.values())):
                sp = root / shard_name
                if not sp.is_file():
                    raise FileNotFoundError(f"Missing adapter shard {sp}")
                hdr, ds = self._read_local_header(sp)
                if isinstance(hdr.get("__metadata__"), dict):
                    self.header_metadata.update({str(k): str(v) for k, v in hdr["__metadata__"].items()})
                self._local_shards[shard_name] = sp
                shard_headers[shard_name] = (hdr, ds)
            for k, shard_name in wmap.items():
                hdr, ds = shard_headers[shard_name]
                info = hdr.get(k)
                if not isinstance(info, dict):
                    raise RuntimeError(
                        f"Sharded index key {k!r} missing from local shard {shard_name!r} in {root}"
                    )
                self._meta[k] = (shard_name, info, ds)
            # Also include any undeclared shard tensors so hidden keys cannot evade inspection
            for shard_name, (hdr, ds) in shard_headers.items():
                for k, info in hdr.items():
                    if k != "__metadata__" and isinstance(info, dict) and k not in self._meta:
                        self._meta[k] = (shard_name, info, ds)
            return

        st_files = sorted(root.glob("*.safetensors"))
        if len(st_files) == 1:
            cand = st_files[0]
        else:
            raise FileNotFoundError(
                f"No adapter_model.safetensors found in {root} (binary .bin pickle adapters are not supported)."
            )
        hdr, ds = self._read_local_header(cand)
        self._local_shards[cand.name] = cand
        for k, info in hdr.items():
            if k != "__metadata__" and isinstance(info, dict):
                self._meta[k] = (cand.name, info, ds)

    def _open_remote(self, repo_id: str) -> None:
        self._is_local = False
        self.kind = "hf_peft_safetensors"
        self.resolved_commit = _validate_commit(self.revision)

        def _url(rel: str) -> str:
            return f"https://huggingface.co/{repo_id}/resolve/{self.effective_revision}/{rel}"

        # 1. Fetch adapter_config.json (pins commit on first response)
        cfg_found = False
        prefixed_cfg = f"{self.prefix}adapter_config.json"
        for rel in dict.fromkeys((prefixed_cfg, "adapter_config.json")):
            try:
                raw_cfg, commit = _http_get_with_commit(_url(rel), timeout=20)
                self._record(commit, f"{repo_id}/{rel}")
                parsed_cfg = json.loads(raw_cfg.decode("utf-8"))
                if not isinstance(parsed_cfg, dict):
                    raise ValueError(f"{repo_id}/{rel} must be a JSON object")
                self.config = parsed_cfg
                self.has_config = True
                cfg_found = True
                if self.prefix and rel != prefixed_cfg:
                    self.config_fallback = True
                    self.warnings.append(
                        f"Prefix config {prefixed_cfg!r} not found in {repo_id}; fell back to root adapter_config.json "
                        "(verify rank/alpha match this checkpoint)."
                    )
                break
            except RuntimeError:
                raise
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    raise
            except ValueError:
                raise
        if not cfg_found:
            self.warnings.append("adapter_config.json not found in repo; inferring rank and modules from header.")

        # 2. Try single adapter_model.safetensors (99.9% of PEFT repos)
        single_rel = f"{self.prefix}adapter_model.safetensors"
        try:
            len_bytes, commit_len = _http_range_with_commit(_url(single_rel), 0, 7, timeout=30)
            self._record(commit_len, f"{repo_id}/{single_rel} header-len")
            if len(len_bytes) < 8:
                raise RuntimeError(f"Truncated safetensors header length ({len(len_bytes)} < 8 bytes) for {repo_id}/{single_rel}")
            hdr_len = validate_safetensors_header_len(struct.unpack("<Q", len_bytes)[0], f"{repo_id}/{single_rel}")
            hdr_raw, commit_hdr = _http_range_with_commit(_url(single_rel), 8, 8 + hdr_len - 1, timeout=60)
            self._record(commit_hdr, f"{repo_id}/{single_rel} header")
            hdr = parse_safetensors_header_bytes(hdr_raw, context=f"{repo_id}/{single_rel}")
            if isinstance(hdr.get("__metadata__"), dict):
                self.header_metadata.update({str(k): str(v) for k, v in hdr["__metadata__"].items()})
            ds = 8 + hdr_len
            for k, info in hdr.items():
                if k != "__metadata__" and isinstance(info, dict):
                    self._meta[k] = (single_rel, info, ds)
            return
        except RuntimeError:
            raise
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise

        # 3. Fallback: sharded adapter_model.safetensors.index.json
        idx_rel = f"{self.prefix}adapter_model.safetensors.index.json"
        try:
            idx_raw, commit_idx = _http_get_with_commit(_url(idx_rel), timeout=20)
            self._record(commit_idx, f"{repo_id}/{idx_rel}")
            idx = json.loads(idx_raw.decode("utf-8"))
            wmap = idx.get("weight_map")
            if not isinstance(wmap, dict) or not wmap:
                raise RuntimeError(f"Malformed {idx_rel} in {repo_id}")
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise FileNotFoundError(
                    f"No adapter_model.safetensors (or sharded index) found in {repo_id} at revision {self.revision!r}. "
                    "Only .safetensors PEFT adapters are supported."
                ) from exc
            raise

        shard_headers: dict[str, tuple[dict[str, Any], int]] = {}
        for shard_name in sorted(set(wmap.values())):
            shard_rel = f"{self.prefix}{shard_name}"
            len_bytes, c1 = _http_range_with_commit(_url(shard_rel), 0, 7, timeout=30)
            self._record(c1, f"{repo_id}/{shard_rel} header-len")
            if len(len_bytes) < 8:
                raise RuntimeError(f"Truncated safetensors header length for {repo_id}/{shard_rel}")
            hdr_len = validate_safetensors_header_len(struct.unpack("<Q", len_bytes)[0], f"{repo_id}/{shard_rel}")
            hdr_raw, c2 = _http_range_with_commit(_url(shard_rel), 8, 8 + hdr_len - 1, timeout=60)
            self._record(c2, f"{repo_id}/{shard_rel} header")
            hdr_s = parse_safetensors_header_bytes(hdr_raw, context=f"{repo_id}/{shard_rel}")
            if isinstance(hdr_s.get("__metadata__"), dict):
                self.header_metadata.update({str(k): str(v) for k, v in hdr_s["__metadata__"].items()})
            shard_headers[shard_rel] = (hdr_s, 8 + hdr_len)
        for k, shard_name in wmap.items():
            shard_rel = f"{self.prefix}{shard_name}"
            hdr, ds = shard_headers[shard_rel]
            info = hdr.get(k)
            if not isinstance(info, dict):
                raise RuntimeError(
                    f"Sharded index key {k!r} missing from remote shard {shard_rel!r} in {repo_id}"
                )
            self._meta[k] = (shard_rel, info, ds)
        for shard_rel, (hdr, ds) in shard_headers.items():
            for k, info in hdr.items():
                if k != "__metadata__" and isinstance(info, dict) and k not in self._meta:
                    self._meta[k] = (shard_rel, info, ds)

    @property
    def tensor_names(self) -> list[str]:
        return list(self._meta.keys())

    def get_meta(self, key: str) -> tuple[str, list[int], int]:
        _, info, _ = self._meta[key]
        s, e = info["data_offsets"]
        if s < 0 or e < s:
            raise RuntimeError(f"Invalid safetensors data_offsets [{s}, {e}] for {self.target}/{key}")
        return str(info["dtype"]), [int(d) for d in info["shape"]], int(e - s)

    def fetch_tensors(
        self,
        keys: list[str],
        *,
        max_workers: int = 6,
        preserve_f64: bool = False,
    ) -> tuple[dict[str, torch.Tensor], float]:
        """Fetch selected adapter tensors (local file seek or commit-pinned HF HTTP Range)."""
        uniq = [k for k in dict.fromkeys(keys) if k in self._meta]
        if not uniq:
            return {}, 0.0

        def _validate_offsets(k: str, info: dict[str, Any]) -> tuple[int, int, str, list[int]]:
            s, e = info["data_offsets"]
            if s < 0 or e < s:
                raise RuntimeError(f"Invalid safetensors data_offsets [{s}, {e}] for {self.target}/{k}")
            dt = str(info["dtype"])
            sh = [int(d) for d in info["shape"]]
            if dt not in _ST_DTYPES:
                raise ValueError(f"Unsupported LoRA safetensors dtype {dt!r} for {self.target}/{k}")
            numel = 1
            for dim in sh:
                numel *= dim
            exp_bytes = numel * _ST_DTYPES[dt][1]
            if (e - s) != exp_bytes:
                raise RuntimeError(
                    f"Safetensors byte-length mismatch for {self.target}/{k}: "
                    f"data_offsets span {e - s} bytes, expected {exp_bytes} for {dt} {sh}"
                )
            return int(s), int(e), dt, sh

        if self._is_local:
            out: dict[str, torch.Tensor] = {}
            total_bytes = 0
            by_shard: dict[str, list[str]] = {}
            for k in uniq:
                by_shard.setdefault(self._meta[k][0], []).append(k)
            for shard_name, ks in by_shard.items():
                sp = self._local_shards[shard_name]
                with sp.open("rb") as f:
                    for k in ks:
                        _, info, ds = self._meta[k]
                        s, e, dt, sh = _validate_offsets(k, info)
                        nbytes = int(e - s)
                        if nbytes == 0:
                            raw = b""
                        else:
                            f.seek(ds + s)
                            raw = f.read(nbytes)
                            if len(raw) != nbytes:
                                raise OSError(f"Truncated local tensor payload for {sp}/{k}: {len(raw)} != {nbytes}")
                        total_bytes += len(raw)
                        out[k] = decode_safetensors_tensor(raw, dt, sh, preserve_f64=preserve_f64)
            return out, total_bytes / (1024.0 * 1024.0)

        # Remote: fetch via commit-pinned HTTP Range (parallel across keys when safe)
        def _fetch_one(k: str) -> tuple[str, torch.Tensor, str | None, int]:
            shard_rel, info, ds = self._meta[k]
            s, e, dt, sh = _validate_offsets(k, info)
            if e == s:
                return k, decode_safetensors_tensor(b"", dt, sh, preserve_f64=preserve_f64), None, 0
            url = f"https://huggingface.co/{self.target}/resolve/{self.effective_revision}/{shard_rel}"
            raw, commit = _http_range_with_commit(url, ds + s, ds + e - 1, timeout=120)
            if len(raw) != (e - s):
                raise OSError(f"Truncated safetensors payload for {self.target}/{k}: received {len(raw)} of {e - s} bytes")
            ten = decode_safetensors_tensor(raw, dt, sh, preserve_f64=preserve_f64)
            return k, ten, commit, len(raw)

        out = {}
        total_bytes = 0
        # Keep requests sequential until an immutable 40-char commit SHA is pinned (handles late SHA discovery!)
        idx_i = 0
        while self.resolved_commit is None and idx_i < len(uniq):
            k0, t0, c0, b0 = _fetch_one(uniq[idx_i])
            self._record(c0, f"{self.target}/{k0}")
            out[k0] = t0
            total_bytes += b0
            idx_i += 1

        rest = uniq[idx_i:]
        if len(rest) <= 1 or max_workers <= 1:
            for k in rest:
                kk, tt, cc, bb = _fetch_one(k)
                self._record(cc, f"{self.target}/{kk}")
                out[kk] = tt
                total_bytes += bb
        else:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(rest))) as ex:
                futs = [ex.submit(_fetch_one, k) for k in rest]
                for fut in futs:
                    kk, tt, cc, bb = fut.result()
                    self._record(cc, f"{self.target}/{kk}")
                    out[kk] = tt
                    total_bytes += bb
        return out, total_bytes / (1024.0 * 1024.0)


# ---------------------------------------------------------------------------
# PEFT key parsing & adapter config validation
# ---------------------------------------------------------------------------

_MOE_EXPERT_PATH_RE = re.compile(r"(?:^|\.)experts\.(\d+)\.")


def _canonical_module_name(subpath: str) -> str:
    leaf = subpath.rsplit(".", 1)[-1]
    canon = _MODULE_ALIAS_MAP.get(leaf, leaf)
    # Disambiguate GPT-2 attn.c_proj vs mlp.c_proj so they never collide as duplicate aliases
    if canon == "c_proj":
        parts = subpath.split(".")
        if "mlp" in parts:
            canon = "mlp.c_proj"
        elif "attn" in parts or "self_attn" in parts or "attention" in parts:
            canon = "attn.c_proj"
    m_exp = _MOE_EXPERT_PATH_RE.search(subpath)
    if m_exp:
        return f"experts.{m_exp.group(1)}.{canon}"
    if "shared_experts." in subpath or "shared_expert." in subpath:
        return f"shared_experts.{canon}"
    return canon


def _parse_peft_inventory(
    tensor_names: list[str],
) -> tuple[
    dict[int, dict[str, dict[str, str]]],           # chosen adapter: layer -> mod -> {A, B, mag, A_bias, B_bias}
    dict[str, int],                                 # adapter_name -> count (across layer + non_layer + vision LoRA)
    str | None,                                     # selected adapter name
    list[str],                                      # non_layer_lora_keys (strict PEFT LoRA roles only!)
    list[str],                                      # vision_audio_lora_keys (strict PEFT LoRA roles only!)
    list[str],                                      # unrecognized_or_full_weight_keys
    bool,                                           # has_dora_magnitude
    list[str],                                      # warnings
    dict[str, dict[int, dict[str, dict[str, str]]]],  # all_adapters_layer_inv
    dict[str, dict[str, dict[str, str]]],           # aux_lora_pairs: adapter -> mod_path -> {A, B, mag, A_bias, B_bias}
]:
    """Parse PEFT LoRA safetensors keys strictly by recognized PEFT LoRA roles.

    Any key that does NOT carry a valid PEFT LoRA role suffix (``lora_A``, ``lora_B``,
    ``lora_embedding_A``, ``lora_embedding_B``, ``lora_magnitude_vector``) — including
    ``modules_to_save``, full weights under ``vision_tower``/``mtp.``, or keys merely
    containing ``lora_`` such as ``lora_payload.weight`` — is captured in ``unrecognized``.
    """
    by_adapter: dict[str, dict[int, dict[str, dict[str, str]]]] = {}
    aux_lora_by_adapter: dict[str, dict[str, dict[str, str]]] = {}
    adapter_counts: dict[str, int] = {}
    non_layer: list[str] = []
    vision_audio: list[str] = []
    unrecognized: list[str] = []
    has_dora_mag = False
    warnings: list[str] = []

    def _role_from(role_raw: str, leaf_kind: str) -> str:
        if role_raw in ("lora_A", "lora_embedding_A"):
            return "A_bias" if leaf_kind == "bias" else "A"
        if role_raw in ("lora_B", "lora_embedding_B"):
            return "B_bias" if leaf_kind == "bias" else "B"
        return "mag"

    for k in sorted(tensor_names):
        low = k.lower()
        is_vis = any(tok in low for tok in _NON_LLM_SUBSTRS)
        if is_vis:
            mn = _NON_LAYER_LORA_PAT.match(k)
            if not mn:
                # Non-LoRA vision/audio full weight (e.g. vision modules_to_save) MUST NOT be skipped!
                unrecognized.append(k)
                continue
            mod_path, role_raw = mn.group(1), mn.group(2)
            adapter_name = mn.group(3) or "default"
            leaf_kind = mn.group(4) or "weight"
            role = _role_from(role_raw, leaf_kind)
            if role == "mag":
                has_dora_mag = True
            vision_audio.append(k)
            adapter_counts[adapter_name] = adapter_counts.get(adapter_name, 0) + 1
            slot = aux_lora_by_adapter.setdefault(adapter_name, {}).setdefault(mod_path, {})
            if role in slot and slot[role] != k:
                raise ValueError(f"Duplicate/ambiguous PEFT tensor alias for {mod_path} ({role}): {slot[role]!r} vs {k!r}")
            slot[role] = k
            continue

        m = _LAYER_MOD_PAT.search(k)
        if not m:
            mn = _NON_LAYER_LORA_PAT.match(k)
            if not mn:
                unrecognized.append(k)
                continue
            mod_path, role_raw = mn.group(1), mn.group(2)
            adapter_name = mn.group(3) or "default"
            leaf_kind = mn.group(4) or "weight"
            role = _role_from(role_raw, leaf_kind)
            if role == "mag":
                has_dora_mag = True
            non_layer.append(k)
            adapter_counts[adapter_name] = adapter_counts.get(adapter_name, 0) + 1
            slot = aux_lora_by_adapter.setdefault(adapter_name, {}).setdefault(mod_path, {})
            if role in slot and slot[role] != k:
                raise ValueError(f"Duplicate/ambiguous PEFT tensor alias for {mod_path} ({role}): {slot[role]!r} vs {k!r}")
            slot[role] = k
            continue

        l_idx = int(m.group(1))
        mod_path = m.group(2)
        role_raw = m.group(3)
        adapter_name = m.group(4) or "default"
        leaf_kind = m.group(5) or "weight"
        role = _role_from(role_raw, leaf_kind)
        if role == "mag":
            has_dora_mag = True
        mod = _canonical_module_name(mod_path)
        adapter_counts[adapter_name] = adapter_counts.get(adapter_name, 0) + 1
        slot = by_adapter.setdefault(adapter_name, {}).setdefault(l_idx, {}).setdefault(mod, {})
        if role in slot and slot[role] != k:
            raise ValueError(
                f"Duplicate/ambiguous PEFT tensor alias for adapter {adapter_name!r} "
                f"layer {l_idx} {mod} ({role}): {slot[role]!r} vs {k!r}"
            )
        slot[role] = k

    if not by_adapter:
        return {}, adapter_counts, None, non_layer, vision_audio, unrecognized, has_dora_mag, warnings, by_adapter, aux_lora_by_adapter

    if "default" in by_adapter:
        chosen = "default"
    else:
        chosen = sorted(by_adapter.keys())[0]
    if len(adapter_counts) > 1:
        warnings.append(
            f"Multiple PEFT adapter namespaces found ({sorted(adapter_counts.keys())}); primary metrics use {chosen!r}."
        )
    return by_adapter[chosen], adapter_counts, chosen, non_layer, vision_audio, unrecognized, has_dora_mag, warnings, by_adapter, aux_lora_by_adapter


def _match_peft_pattern(pattern_map: Any, full_key: str, mod_name: str, default_val: float | int | None) -> float | int | None:
    """Resolve PEFT ``alpha_pattern`` or ``rank_pattern`` using PEFT's exact module-path matching rules."""
    if not isinstance(pattern_map, dict) or not pattern_map:
        return default_val
    # Strip trailing .lora_A/.lora_B/... and PEFT's base_model.model. wrapper prefix
    mod_path = re.sub(r"\.(lora_A|lora_B|lora_embedding_A|lora_embedding_B|lora_magnitude_vector).*$", "", full_key)
    clean_paths = [mod_path]
    for pfx in ("base_model.model.", "base_model."):
        if mod_path.startswith(pfx):
            clean_paths.append(mod_path[len(pfx):])
    for pat, val in pattern_map.items():
        if not isinstance(pat, str) or isinstance(val, bool) or not isinstance(val, (int, float)):
            continue
        for cp in clean_paths:
            if cp == pat or cp.endswith("." + pat) or mod_name == pat:
                return val
            try:
                if re.match(rf"(?:.*\.)?({pat})$", cp) or re.fullmatch(pat, cp):
                    return val
            except re.error:
                pass
    return default_val


def _module_effective_scale(
    cfg: dict[str, Any],
    full_key: str,
    mod_name: str,
    tensor_r: int,
    declared_r: int | None,
    lora_alpha: float | None,
    use_rslora: bool,
) -> float | None:
    r_val = _match_peft_pattern(cfg.get("rank_pattern"), full_key, mod_name, declared_r or tensor_r)
    a_val = _match_peft_pattern(cfg.get("alpha_pattern"), full_key, mod_name, lora_alpha)
    r_eff = int(r_val) if r_val is not None and int(r_val) > 0 else tensor_r
    if a_val is None:
        return None
    return _compute_effective_scale(r_eff, float(a_val), use_rslora)


def _configs_match_effective_scales(
    t_cfg: dict[str, Any],
    v_cfg: dict[str, Any],
    t_all_inv: dict[str, dict[int, dict[str, dict[str, str]]]],
    v_all_inv: dict[str, dict[int, dict[str, dict[str, str]]]],
    t_aux_inv: dict[str, dict[str, dict[str, str]]],
    v_aux_inv: dict[str, dict[str, dict[str, str]]],
    t_src: _LoraSource,
    v_src: _LoraSource,
    t_r: int | None,
    v_r: int | None,
    t_alpha: float | None,
    v_alpha: float | None,
    t_rslora: bool,
    v_rslora: bool,
    t_dora: bool,
    v_dora: bool,
) -> bool:
    """Return True only when BOTH adapters have verified configs applying identical scaling to every module."""
    if not (t_src.has_config and v_src.has_config):
        return False
    if t_dora != v_dora:
        return False
    if t_src.config_fallback or v_src.config_fallback:
        return False
    t_g = _compute_effective_scale(t_r, t_alpha, t_rslora)
    v_g = _compute_effective_scale(v_r, v_alpha, v_rslora)
    if t_g is None or v_g is None:
        return False
    if abs(t_g - v_g) > 1e-6 * max(abs(t_g), abs(v_g), 1.0):
        return False
    if set(t_all_inv.keys()) != set(v_all_inv.keys()):
        return False
    for adp in t_all_inv:
        t_inv = t_all_inv[adp]
        v_inv = v_all_inv[adp]
        all_layers = set(t_inv.keys()) | set(v_inv.keys())
        for l in all_layers:
            t_mods = t_inv.get(l) or {}
            v_mods = v_inv.get(l) or {}
            if set(t_mods.keys()) != set(v_mods.keys()):
                return False
            for m in t_mods:
                tbk = t_mods[m].get("B")
                vbk = v_mods[m].get("B")
                if not tbk or not vbk:
                    return False
                _, t_sh, _ = t_src.get_meta(tbk)
                _, v_sh, _ = v_src.get_meta(vbk)
                if len(t_sh) != 2 or len(v_sh) != 2 or t_sh != v_sh:
                    return False
                ts = _module_effective_scale(t_cfg, tbk, m, int(t_sh[1]), t_r, t_alpha, t_rslora)
                vs = _module_effective_scale(v_cfg, vbk, m, int(v_sh[1]), v_r, v_alpha, v_rslora)
                if ts is None or vs is None or abs(ts - vs) > 1e-6 * max(abs(ts), abs(vs), 1.0):
                    return False
    if set(t_aux_inv.keys()) != set(v_aux_inv.keys()):
        return False
    for adp in t_aux_inv:
        if set(t_aux_inv[adp].keys()) != set(v_aux_inv[adp].keys()):
            return False
        for mp in t_aux_inv[adp]:
            tbk = t_aux_inv[adp][mp].get("B")
            vbk = v_aux_inv[adp][mp].get("B")
            if not tbk or not vbk:
                return False
            _, t_sh, _ = t_src.get_meta(tbk)
            _, v_sh, _ = v_src.get_meta(vbk)
            if len(t_sh) != 2 or len(v_sh) != 2 or t_sh != v_sh:
                return False
            leaf = mp.rsplit(".", 1)[-1]
            ts = _module_effective_scale(t_cfg, tbk, leaf, int(t_sh[1]), t_r, t_alpha, t_rslora)
            vs = _module_effective_scale(v_cfg, vbk, leaf, int(v_sh[1]), v_r, v_alpha, v_rslora)
            if ts is None or vs is None or abs(ts - vs) > 1e-6 * max(abs(ts), abs(vs), 1.0):
                return False
    return True


def _validate_adapter_config(cfg: dict[str, Any]) -> tuple[str, int | None, float | None, bool, bool, str | None]:
    peft_type = str(cfg.get("peft_type") or "LORA").strip().upper()
    if peft_type != "LORA":
        raise ValueError(f"Unsupported PEFT adapter type {peft_type!r}; weight-mri lora-hf supports LORA/DoRA/rsLoRA only.")

    r_raw = cfg.get("r")
    declared_r: int | None = None
    if r_raw is not None:
        if isinstance(r_raw, bool) or not isinstance(r_raw, int) or r_raw <= 0:
            raise ValueError(f"Invalid adapter_config.json r={r_raw!r}; expected positive integer.")
        declared_r = int(r_raw)

    alpha_raw = cfg.get("lora_alpha")
    lora_alpha: float | None = None
    if alpha_raw is not None:
        if isinstance(alpha_raw, bool) or not isinstance(alpha_raw, (int, float)) or not math.isfinite(float(alpha_raw)):
            raise ValueError(f"Invalid adapter_config.json lora_alpha={alpha_raw!r}; expected finite number.")
        lora_alpha = float(alpha_raw)

    use_rslora = bool(cfg.get("use_rslora", False))
    use_dora = bool(cfg.get("use_dora", False))
    base_raw = cfg.get("base_model_name_or_path")
    base_model = str(base_raw).strip() if isinstance(base_raw, str) and base_raw.strip() else None
    return peft_type, declared_r, lora_alpha, use_rslora, use_dora, base_model


def _compute_effective_scale(r: int | None, alpha: float | None, use_rslora: bool) -> float | None:
    if r is None or r <= 0 or alpha is None:
        return None
    return float(alpha / math.sqrt(float(r))) if use_rslora else float(alpha / float(r))


def _pick_even_layers(all_layers: list[int], max_layers: int) -> list[int]:
    if len(all_layers) <= max_layers or max_layers <= 0:
        return list(all_layers)
    idxs = [int(round(i * (len(all_layers) - 1) / (max_layers - 1))) for i in range(max_layers)]
    seen: set[int] = set()
    out: list[int] = []
    for ix in idxs:
        if ix not in seen:
            seen.add(ix)
            out.append(all_layers[ix])
    return out


def _matched_vocab_null(
    W_white_rows: torch.Tensor,
    M_t: torch.Tensor,
    cluster_indices: dict[str, list[int]],
    *,
    n_trials: int = 128,
    vocab_all_rows: torch.Tensor | None = None,
    compute_top_token_null: bool = True,
) -> tuple[float, float | None]:
    """Compute exact Haar-random orthogonal rotation null (p95) preserving M_t's full singular spectrum & correlations.

    Because ``(Q @ M_t)(Q @ M_t)^T = (Q @ U_m) diag(S_m^2) (Q @ U_m)^T``, drawing Haar-uniform
    orthonormal frames ``Q_r`` of shape ``[D, r_eff]`` weighted by the exact singular values ``S_m``
    of ``M_t`` produces the exact distribution of uniformly rotating ``M_t`` in ``O(D)``.
    """
    D, K = int(M_t.shape[0]), int(M_t.shape[1])
    if D <= 0 or K <= 0 or W_white_rows.shape[0] == 0:
        return 1.0, (1.0 if compute_top_token_null else None)
    S_m = torch.linalg.svdvals(M_t.double()).float()
    s_max = float(S_m.max().item()) if S_m.numel() > 0 else 0.0
    S_eff = S_m[S_m > max(1e-6 * s_max, 1e-12)]
    r_eff = int(S_eff.numel())
    if r_eff == 0:
        return 1.0, (1.0 if compute_top_token_null else None)

    gen = torch.Generator().manual_seed(2026070)
    neut_idx = cluster_indices.get("neutral_control") or []
    non_neut_clusters = {c: idxs for c, idxs in cluster_indices.items() if c != "neutral_control" and idxs}
    null_lifts: list[float] = []
    null_tops: list[float] = []

    for _ in range(n_trials):
        G = torch.randn((D, r_eff), generator=gen, dtype=torch.float32)
        Q_r, R_r = torch.linalg.qr(G, mode="reduced")
        diag_sgn = torch.where(torch.diagonal(R_r) >= 0, 1.0, -1.0)
        M_rot = (Q_r * diag_sgn.unsqueeze(0)) * S_eff.unsqueeze(0)  # [D, r_eff]

        P_dom = W_white_rows @ M_rot
        e_dom = (P_dom * P_dom).sum(dim=1).numpy()
        e_dom = e_dom / (float(e_dom.mean()) + 1e-12)
        neut_v = float(e_dom[neut_idx].mean()) if neut_idx else 1.0
        if non_neut_clusters:
            best_c = max(float(e_dom[idxs].mean()) for idxs in non_neut_clusters.values())
            null_lifts.append(best_c / max(neut_v, 1e-12))
        else:
            null_lifts.append(1.0)

        if compute_top_token_null:
            if vocab_all_rows is not None and vocab_all_rows.shape[0] > 0:
                P_v = vocab_all_rows @ M_rot
                e_v = (P_v * P_v).sum(dim=1).numpy()
                e_v = e_v / (float(e_v.mean()) + 1e-12)
                null_tops.append(float(e_v.max()))
            else:
                null_tops.append(float(e_dom.max()))

    lift_p95 = round(float(np.percentile(null_lifts, 95)), 3)
    top_p95 = round(float(np.percentile(null_tops, 95)), 2) if (compute_top_token_null and null_tops) else None
    return lift_p95, top_p95


# ---------------------------------------------------------------------------
# Experimental zero-inference --vocab-xray (calibrated against matched null)
# ---------------------------------------------------------------------------

def _run_lora_vocab_xray(
    late_b_by_layer: dict[int, torch.Tensor],
    module_used: str,
    base_model: str,
    *,
    base_revision: str = "main",
    base_prefix: str = "",
    full_vocab: bool = False,
    extra_tokens: list[str] | None = None,
) -> LoraVocabXrayResult:
    """Project late-layer LoRA ``B`` output subspaces onto whitened base ``lm_head`` (experimental, zero inference)."""
    mode = "full_vocab" if full_vocab else "domain_clusters"
    layers_sorted = sorted(late_b_by_layer.keys())
    if not layers_sorted:
        return LoraVocabXrayResult(
            mode=mode,
            base_model=base_model,
            base_commit=None,
            unembed_key=None,
            module_used=module_used,
            skipped_reason="no non-dead late-layer B matrices available for vocabulary X-ray",
        )

    hidden_dim = int(late_b_by_layer[layers_sorted[0]].shape[0])

    # Build combined late-layer subspace matrix M_t [hidden_dim, K] weighted by ||B_l||_F^2
    u_parts: list[torch.Tensor] = []
    frobs: list[float] = []
    used_layers: list[int] = []
    for l in layers_sorted:
        B_l = late_b_by_layer[l]
        if int(B_l.shape[0]) != hidden_dim:
            continue
        U_w, fr = _top_weighted_left_subspace(B_l, top_k=4)
        if fr > 1e-12:
            u_parts.append(U_w)
            frobs.append(fr)
            used_layers.append(l)
    if not u_parts:
        return LoraVocabXrayResult(
            mode=mode,
            base_model=base_model,
            base_commit=None,
            unembed_key=None,
            module_used=module_used,
            skipped_reason="all late-layer B matrices are zero (dead adapter)",
        )

    weights = np.array([f * f for f in frobs], dtype=np.float64)
    weights /= float(weights.sum()) + 1e-18
    M_t = torch.cat([u * math.sqrt(float(w)) for u, w in zip(u_parts, weights)], dim=1).float()  # [D, K]

    # Open base model checkpoint (local or commit-pinned HF)
    p_base = Path(base_model)
    local_store: LocalSafetensorsStore | None = None
    remote_idx: RemoteSafetensorsIndex | None = None
    if p_base.exists():
        local_store = open_local_safetensors(p_base)
        base_config = local_store.config
        base_names = local_store.tensor_names
    else:
        if base_model.startswith(("/", ".", "~")) or "\\" in base_model or base_model.count("/") != 1:
            return LoraVocabXrayResult(
                mode=mode,
                base_model=base_model,
                base_commit=None,
                unembed_key=None,
                module_used=module_used,
                layers_used=used_layers,
                skipped_reason=(
                    f"base_model {base_model!r} is not an existing local path or valid HF repo ID; "
                    "pass --base <hf_repo_or_local_dir>."
                ),
            )
        remote_idx = open_hf_safetensors(base_model, revision=base_revision, prefix=base_prefix)
        base_config = remote_idx.config
        base_names = remote_idx.tensor_names

    # Load tokenizer vocabulary (commit-pinned on remote_idx; supports vocab.json, tokenizer.json, tiktoken.model)
    vocab = load_vocab_lookup(
        base_model,
        revision=base_revision,
        prefix=base_prefix,
        index=remote_idx,
    )
    if not vocab:
        return LoraVocabXrayResult(
            mode=mode,
            base_model=base_model,
            base_commit=remote_idx.resolved_commit if remote_idx is not None else None,
            unembed_key=None,
            module_used=module_used,
            layers_used=used_layers,
            skipped_reason=f"could not load tokenizer vocab from base model {base_model!r}",
        )

    # Resolve lm_head.weight (or tied embed_tokens.weight)
    unembed_key: str | None = None
    for cand in (
        "lm_head.weight",
        "language_model.lm_head.weight",
        "model.embed_tokens.weight",
        "model.language_model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
        "transformer.wte.weight",
        "embed_tokens.weight",
    ):
        if local_store is not None:
            if cand in local_store.weight_map:
                unembed_key = cand
                break
        elif remote_idx is not None:
            hit = _resolve_key(remote_idx, cand)
            if hit is not None:
                unembed_key = hit
                break

    if unembed_key is None:
        return LoraVocabXrayResult(
            mode=mode,
            base_model=base_model,
            base_commit=remote_idx.resolved_commit if remote_idx is not None else None,
            unembed_key=None,
            module_used=module_used,
            layers_used=used_layers,
            skipped_reason=f"could not find lm_head or embed_tokens weight in {base_model!r}",
        )

    # Verify shape & dtype compatibility before streaming rows
    unembed_shape: list[int] | None = None
    unembed_dtype: str | None = None
    if local_store is not None:
        meta = local_store.get_tensor_meta(unembed_key)
        if meta is not None:
            unembed_dtype, unembed_shape = meta[0], meta[1]
    elif remote_idx is not None:
        base_url = f"https://huggingface.co/{remote_idx.repo_id}/resolve/{remote_idx.effective_revision}"
        shard = remote_idx.weight_map[unembed_key]
        hdr, _ = _get_shard_header(remote_idx, base_url, shard)
        info = hdr.get(unembed_key)
        if isinstance(info, dict) and "shape" in info:
            unembed_dtype = str(info.get("dtype", ""))
            unembed_shape = [int(d) for d in info["shape"]]

    if unembed_shape is None or len(unembed_shape) != 2 or unembed_shape[0] <= 0 or unembed_shape[1] <= 0:
        return LoraVocabXrayResult(
            mode=mode,
            base_model=base_model,
            base_commit=remote_idx.resolved_commit if remote_idx is not None else None,
            unembed_key=unembed_key,
            module_used=module_used,
            layers_used=used_layers,
            skipped_reason=f"invalid unembedding shape {unembed_shape} for {unembed_key}",
        )

    vocab_rows, unembed_cols = unembed_shape[0], unembed_shape[1]
    # Note: MLX packed U32 unembed has packed_cols != hidden_dim; actual dim verified after unpacking rows!
    is_mlx_unembed = (
        (local_store is not None and local_store.is_tensor_mlx_quantized(unembed_key))
        or (
            remote_idx is not None
            and unembed_dtype == "U32"
            and unembed_key.endswith(".weight")
            and f"{unembed_key[:-7]}.scales" in remote_idx.weight_map
            and f"{unembed_key[:-7]}.biases" in remote_idx.weight_map
        )
    )
    if unembed_dtype and unembed_dtype not in _ST_DTYPES and not is_mlx_unembed:
        return LoraVocabXrayResult(
            mode=mode,
            base_model=base_model,
            base_commit=remote_idx.resolved_commit if remote_idx is not None else None,
            unembed_key=unembed_key,
            module_used=module_used,
            layers_used=used_layers,
            skipped_reason=(
                f"unsupported base {unembed_key} dtype {unembed_dtype!r} (e.g. bnb-4bit packed); "
                "pass --base with the floating-point or MLX base model."
            ),
        )
    if not is_mlx_unembed and unembed_cols != hidden_dim:
        return LoraVocabXrayResult(
            mode=mode,
            base_model=base_model,
            base_commit=remote_idx.resolved_commit if remote_idx is not None else None,
            unembed_key=unembed_key,
            module_used=module_used,
            layers_used=used_layers,
            skipped_reason=f"dimension mismatch: base {unembed_key} has hidden_dim={unembed_cols} vs adapter {module_used}.B out_dim={hidden_dim}",
        )

    streamed_mb = 0.0

    # Fetch base final RMSNorm (~10 KB) so tied-embedding models with strong norm scaling
    # (notably Gemma-2/3/4 where final_norm spans [-0.3, 14.0]) map residual space to true logit space!
    final_norm = torch.ones(hidden_dim, dtype=torch.float32)
    norm_key: str | None = None
    for n_cand in (
        "model.norm.weight",
        "model.language_model.norm.weight",
        "language_model.model.norm.weight",
        "transformer.ln_f.weight",
        "norm.weight",
    ):
        if local_store is not None:
            if n_cand in local_store.weight_map:
                norm_key = n_cand
                break
        elif remote_idx is not None:
            nhit = _resolve_key(remote_idx, n_cand)
            if nhit is not None:
                norm_key = nhit
                break
    if norm_key is not None:
        if local_store is not None:
            fn_t = local_store.load_tensors([norm_key]).get(norm_key)
        else:
            assert remote_idx is not None
            nmap, mb_n, _ = stream_hf_tensors(
                base_model,
                [norm_key],
                revision=base_revision,
                prefix=base_prefix,
                index=remote_idx,
            )
            streamed_mb += mb_n
            fn_t = nmap.get(norm_key)
        if fn_t is not None and int(fn_t.numel()) == hidden_dim:
            fn_f = fn_t.float().reshape(hidden_dim)
            if not bool(torch.isfinite(fn_f).all().item()):
                return LoraVocabXrayResult(
                    mode=mode,
                    base_model=base_model,
                    base_commit=remote_idx.resolved_commit if remote_idx is not None else None,
                    unembed_key=unembed_key,
                    module_used=module_used,
                    layers_used=used_layers,
                    streamed_mb=round(streamed_mb, 3),
                    skipped_reason=f"non-finite values in base {norm_key}",
                )
            if _is_gemma_rmsnorm(base_config, fn_f):
                # Gemma-1/2/3 store (weight - 1) centered near 0; Gemma-4 stores direct gamma (median >> 1)
                mtypes = [
                    str(c.get("model_type", "")).lower()
                    for c in (base_config, base_config.get("text_config"))
                    if isinstance(c, dict)
                ]
                if not any("gemma4" in mt for mt in mtypes) and float(fn_f.median().item()) < 0.5:
                    fn_f = fn_f + 1.0
            final_norm = fn_f

    # ------------------------------------------------------------------
    # Mode B: --full-vocab chunked whitened readout over entire lm_head
    # (streamed in 4096-row chunks to avoid allocating 5x float32 copies!)
    # ------------------------------------------------------------------
    if full_vocab:
        if local_store is not None:
            W_full = local_store.load_tensors([unembed_key])[unembed_key]
        else:
            assert remote_idx is not None
            tmap, mb_w, _ = stream_hf_tensors(
                base_model,
                [unembed_key],
                revision=base_revision,
                prefix=base_prefix,
                index=remote_idx,
            )
            streamed_mb += mb_w
            W_full = tmap[unembed_key]

        if W_full.ndim != 2 or int(W_full.shape[1]) != hidden_dim:
            return LoraVocabXrayResult(
                mode=mode,
                base_model=base_model,
                base_commit=remote_idx.resolved_commit if remote_idx is not None else None,
                unembed_key=unembed_key,
                module_used=module_used,
                layers_used=used_layers,
                streamed_mb=round(streamed_mb, 3),
                skipped_reason=f"unpacked {unembed_key} shape {list(W_full.shape)} does not match hidden_dim={hidden_dim}",
            )

        V = int(W_full.shape[0])
        chunk_sz = 4096
        fn_row = final_norm.unsqueeze(0)

        # Pass 1 (chunked): finiteness check + unit-normalized mean vector (zero extra [V, D] copy!)
        sum_u = torch.zeros(hidden_dim, dtype=torch.float64)
        for r0 in range(0, V, chunk_sz):
            r1 = min(V, r0 + chunk_sz)
            blk = W_full[r0:r1].float()
            if not bool(torch.isfinite(blk).all().item()):
                return LoraVocabXrayResult(
                    mode=mode,
                    base_model=base_model,
                    base_commit=remote_idx.resolved_commit if remote_idx is not None else None,
                    unembed_key=unembed_key,
                    module_used=module_used,
                    layers_used=used_layers,
                    streamed_mb=round(streamed_mb, 3),
                    skipped_reason=f"non-finite values in base {unembed_key}",
                )
            blk = blk * fn_row
            blk = blk / blk.norm(dim=1, keepdim=True).clamp(min=1e-8)
            sum_u += blk.double().sum(dim=0)
        mean_u = (sum_u / float(max(V, 1))).float().unsqueeze(0)

        # Pass 2 (chunked): exact centered covariance C = (W_cent^T @ W_cent) / V
        C_acc = torch.zeros((hidden_dim, hidden_dim), dtype=torch.float64)
        for r0 in range(0, V, chunk_sz):
            r1 = min(V, r0 + chunk_sz)
            blk = W_full[r0:r1].float() * fn_row
            blk = blk / blk.norm(dim=1, keepdim=True).clamp(min=1e-8)
            blk = blk - mean_u
            C_acc += (blk.T @ blk).double()
        C = (C_acc / float(max(V, 1))).float()
        evals, evecs = torch.linalg.eigh(C)
        evals_pos = evals.clamp(min=0.0)
        med_ev = float(evals_pos[hidden_dim // 2].item())
        anisotropy = float(evals_pos[-1].item() / max(med_ev, 1e-12)) if hidden_dim > 0 else 1.0
        inv_sqrt = 1.0 / torch.sqrt(evals_pos + 1e-4)
        W_whiten = (evecs * inv_sqrt[None, :]) @ evecs.T  # [D, D]

        # Resolve domain + custom clusters ahead of Pass 3 so we can collect their whitened rows for the matched null
        clusters_fv: dict[str, list[str]] = {k: list(v) for k, v in LORA_DOMAIN_CLUSTERS.items()}
        if extra_tokens:
            clusters_fv["custom"] = list(extra_tokens)
        fv_cluster_tids: dict[str, list[tuple[str, int]]] = {}
        needed_cluster_tids: set[int] = set()
        for cname, probes in clusters_fv.items():
            seen_c: set[int] = set()
            items_c: list[tuple[str, int]] = []
            for p_str in probes:
                hit = _resolve_vocab_token(vocab, p_str)
                if hit is not None and 0 <= hit[1] < V and hit[1] not in seen_c:
                    seen_c.add(hit[1])
                    items_c.append((_decode_vocab_token(hit[0]).strip() or p_str.strip(), hit[1]))
                    needed_cluster_tids.add(hit[1])
            if items_c:
                fv_cluster_tids[cname] = items_c

        # Collect whitened rows for domain clusters (+ full vocab when compact enough for exact top-token null)
        keep_all_for_null = V <= 8192
        null_all_parts: list[torch.Tensor] = []
        cluster_white_by_tid: dict[int, torch.Tensor] = {}

        # Pass 3 (chunked): whiten + project onto M_t directly into 1D energy buffer
        eng = np.empty((V,), dtype=np.float32)
        for r0 in range(0, V, chunk_sz):
            r1 = min(V, r0 + chunk_sz)
            blk = W_full[r0:r1].float() * fn_row
            blk = blk / blk.norm(dim=1, keepdim=True).clamp(min=1e-8)
            blk = (blk - mean_u) @ W_whiten
            blk = blk / blk.norm(dim=1, keepdim=True).clamp(min=1e-8)
            proj = blk @ M_t
            eng[r0:r1] = (proj * proj).sum(dim=1).numpy()
            for tid in needed_cluster_tids:
                if r0 <= tid < r1:
                    cluster_white_by_tid[tid] = blk[tid - r0].clone()
            if keep_all_for_null:
                null_all_parts.append(blk.clone())

        eng = eng / (float(eng.mean()) + 1e-12)

        # Build id -> decoded token table
        id2tok: dict[int, str] = {}
        special_ids: set[int] = set()
        for raw_t, tid in vocab.items():
            if 0 <= tid < V:
                dec = _decode_vocab_token(raw_t)
                id2tok[tid] = dec
                if dec.startswith("<") and dec.endswith(">") and len(dec) >= 3:
                    special_ids.add(tid)

        # Top deduplicated readable vocabulary tokens
        order = np.argsort(eng)[::-1]
        top_tokens: list[list[Any]] = []
        seen_stems: set[str] = set()
        for idx_i in order:
            tid = int(idx_i)
            if tid in special_ids:
                continue
            tok = id2tok.get(tid)
            if not tok or not _is_readable_vocab_token(tok):
                continue
            stem = _canonical_token_stem(tok)
            if stem in seen_stems:
                continue
            seen_stems.add(stem)
            top_tokens.append([tok.strip(), round(float(eng[tid]), 2), "vocab"])
            if len(top_tokens) >= 20:
                break

        top_special = sorted(
            ([id2tok[tid], round(float(eng[tid]), 2)] for tid in special_ids),
            key=lambda x: -x[1],
        )[:5]

        # Score domain + custom clusters and evaluate against matched random-direction null
        dom_scores: dict[str, float] = {}
        custom_token_scores: list[list[Any]] = []
        null_rows_list: list[torch.Tensor] = []
        null_cluster_idx: dict[str, list[int]] = {}
        tid_to_local: dict[int, int] = {}
        for cname, items_c in fv_cluster_tids.items():
            c_vals = [float(eng[tid]) for _, tid in items_c]
            if c_vals:
                dom_scores[cname] = round(float(np.mean(c_vals)), 3)
            if cname == "custom":
                custom_token_scores = sorted(
                    ([disp, round(float(eng[tid]), 2), "custom"] for disp, tid in items_c),
                    key=lambda x: -x[1],
                )
            loc_idxs: list[int] = []
            for _, tid in items_c:
                if tid in cluster_white_by_tid:
                    if tid not in tid_to_local:
                        tid_to_local[tid] = len(null_rows_list)
                        null_rows_list.append(cluster_white_by_tid[tid])
                    loc_idxs.append(tid_to_local[tid])
            if loc_idxs:
                null_cluster_idx[cname] = loc_idxs

        null_lift_p95: float = 1.0
        null_tok_p95: float | None = None
        if null_rows_list:
            v_all = torch.cat(null_all_parts, dim=0) if (keep_all_for_null and null_all_parts) else None
            null_lift_p95, null_tok_p95 = _matched_vocab_null(
                torch.stack(null_rows_list, dim=0),
                M_t,
                null_cluster_idx,
                vocab_all_rows=v_all,
                compute_top_token_null=keep_all_for_null,
            )

        neut = dom_scores.get("neutral_control", 1.0)
        non_neut = {k_: v_ for k_, v_ in dom_scores.items() if k_ != "neutral_control"}
        raw_dom = max(non_neut, key=lambda k_: non_neut[k_]) if non_neut else "neutral_control"
        lift = round(non_neut[raw_dom] / max(neut, 1e-12), 2) if non_neut else 1.0
        sig_thresh = max(null_lift_p95, 1.25)
        dom = raw_dom if (non_neut and lift > sig_thresh) else "NO_SIGNIFICANT_DOMAIN"

        return LoraVocabXrayResult(
            mode=mode,
            base_model=base_model,
            base_commit=remote_idx.resolved_commit if remote_idx is not None else None,
            unembed_key=unembed_key,
            module_used=module_used,
            layers_used=used_layers,
            n_tokens_probed=V,
            anisotropy_ratio=round(anisotropy, 1),
            dominant_domain=dom,
            dominant_lift_vs_neutral=lift,
            raw_top_domain=raw_dom,
            null_domain_lift_p95=null_lift_p95,
            null_top_token_p95=null_tok_p95,
            experimental=True,
            domain_scores=dom_scores,
            top_tokens=top_tokens,
            top_special_tokens=top_special,
            custom_token_scores=custom_token_scores,
            streamed_mb=round(streamed_mb, 3),
        )

    # ------------------------------------------------------------------
    # Mode A: Fast ~1.5-4 MB curated multi-domain cluster X-ray
    # ------------------------------------------------------------------
    clusters: dict[str, list[str]] = {k: list(v) for k, v in LORA_DOMAIN_CLUSTERS.items()}
    if extra_tokens:
        clusters["custom"] = list(extra_tokens)

    entries: list[tuple[str, str, int]] = []
    seen_pair: set[tuple[str, int]] = set()
    needed_ids: list[int] = []
    for cname, probes in clusters.items():
        for p_str in probes:
            hit = _resolve_vocab_token(vocab, p_str)
            if hit is None:
                continue
            raw_tok, tid = hit
            if not (0 <= tid < vocab_rows):
                continue
            if (cname, tid) in seen_pair:
                continue
            seen_pair.add((cname, tid))
            entries.append((cname, _decode_vocab_token(raw_tok).strip() or p_str.strip(), tid))
            needed_ids.append(tid)

    # Also resolve a few key special tokens if present
    special_entries: list[tuple[str, int]] = []
    for sp in ("<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>", "<think>", "</think>", "<|eot_id|>"):
        if sp in vocab and 0 <= vocab[sp] < vocab_rows:
            special_entries.append((sp, vocab[sp]))
            needed_ids.append(vocab[sp])

    uniq_ids = sorted(set(needed_ids))
    if len(entries) < 8:
        return LoraVocabXrayResult(
            mode=mode,
            base_model=base_model,
            base_commit=remote_idx.resolved_commit if remote_idx is not None else None,
            unembed_key=unembed_key,
            module_used=module_used,
            layers_used=used_layers,
            n_tokens_probed=len(entries),
            skipped_reason=f"only {len(entries)} domain probe tokens resolved in {base_model!r}",
        )

    row_map: dict[int, torch.Tensor] = {}
    if local_store is not None:
        for tid in uniq_ids:
            row_map[tid] = local_store.read_tensor_row(unembed_key, tid)
    else:
        assert remote_idx is not None
        base_url = f"https://huggingface.co/{remote_idx.repo_id}/resolve/{remote_idx.effective_revision}"
        shard = remote_idx.weight_map[unembed_key]
        # Prime shard header & pin commit on main thread BEFORE worker pool
        hdr, _ = _get_shard_header(remote_idx, base_url, shard)
        info_u = hdr[unembed_key]
        mlx_bits, mlx_gs = _mlx_quant_params(base_config)
        bpe = 4 if info_u["dtype"] == "U32" else (2 if info_u["dtype"] in ("BF16", "F16") else 4)
        bytes_per_row = int(info_u["shape"][1]) * bpe

        def _fetch_row_id(tid: int) -> tuple[int, torch.Tensor]:
            row, dt = _fetch_safetensors_row(remote_idx, base_url, unembed_key, tid)
            if row.numel() > 0 and dt == "U32" and unembed_key.endswith(".weight"):
                base_k = unembed_key[:-7]
                sk, bk = f"{base_k}.scales", f"{base_k}.biases"
                if sk in remote_idx.weight_map and bk in remote_idx.weight_map:
                    sc, _ = _fetch_safetensors_row(remote_idx, base_url, sk, tid)
                    bi, _ = _fetch_safetensors_row(remote_idx, base_url, bk, tid)
                    row = dequantize_mlx_affine(row, sc, bi, bits=mlx_bits, group_size=mlx_gs)
            return tid, row.float()

        # Keep row fetches sequential until an immutable 40-char commit SHA is pinned
        start_i = 0
        while remote_idx.resolved_commit is None and start_i < len(uniq_ids):
            t0_id, r0 = _fetch_row_id(uniq_ids[start_i])
            row_map[t0_id] = r0
            start_i += 1
        rest_ids = uniq_ids[start_i:]
        if rest_ids:
            with ThreadPoolExecutor(max_workers=min(8, len(rest_ids))) as ex:
                futs = [ex.submit(_fetch_row_id, tid) for tid in rest_ids]
                for fut in futs:
                    tid, row = fut.result()
                    row_map[tid] = row
        streamed_mb += (len(uniq_ids) * bytes_per_row) / (1024.0 * 1024.0)

    active_entries: list[tuple[str, str, int]] = []
    rows_list: list[torch.Tensor] = []
    for cname, disp, tid in entries:
        r = row_map.get(tid)
        if r is not None and int(r.numel()) == hidden_dim:
            if not bool(torch.isfinite(r).all().item()):
                return LoraVocabXrayResult(
                    mode=mode,
                    base_model=base_model,
                    base_commit=remote_idx.resolved_commit if remote_idx is not None else None,
                    unembed_key=unembed_key,
                    module_used=module_used,
                    layers_used=used_layers,
                    streamed_mb=round(streamed_mb, 3),
                    skipped_reason=f"non-finite values in base {unembed_key} row {tid}",
                )
            active_entries.append((cname, disp, tid))
            rows_list.append(r.reshape(hidden_dim))

    if len(rows_list) < 8:
        return LoraVocabXrayResult(
            mode=mode,
            base_model=base_model,
            base_commit=remote_idx.resolved_commit if remote_idx is not None else None,
            unembed_key=unembed_key,
            module_used=module_used,
            layers_used=used_layers,
            n_tokens_probed=len(rows_list),
            streamed_mb=round(streamed_mb, 3),
            skipped_reason="base unembedding row dimension did not match adapter hidden_dim",
        )

    M = torch.stack(rows_list, dim=0) * final_norm.unsqueeze(0)
    M = M / M.norm(dim=1, keepdim=True).clamp(min=1e-8)
    M_c = M - M.mean(dim=0, keepdim=True)
    # Compact SVD shrinkage whitening in N_probe dual space (~1 ms even when N_probe << D)
    U_m, S_m, Vt_m = torch.linalg.svd(M_c, full_matrices=False)
    s2 = S_m * S_m
    med_s2 = float(s2[len(s2) // 2].item()) if len(s2) > 0 else 1.0
    anisotropy = float(s2[0].item() / max(med_s2, 1e-12)) if len(s2) > 0 else 1.0
    lam = 0.02 * float(s2.mean().item()) if len(s2) > 0 else 1e-4
    scale = S_m / torch.sqrt(s2 + float(M_c.shape[0]) * max(lam, 1e-8))
    M_w = (U_m * scale[None, :]) @ Vt_m
    M_w = M_w / M_w.norm(dim=1, keepdim=True).clamp(min=1e-8)

    proj = M_w @ M_t
    eng = (proj * proj).sum(dim=1).numpy()
    eng = eng / (float(eng.mean()) + 1e-12)

    dom_scores = {}
    cluster_idx_map: dict[str, list[int]] = {}
    custom_token_scores: list[list[Any]] = []
    for cname in clusters:
        idxs = [i for i, e in enumerate(active_entries) if e[0] == cname]
        if idxs:
            cluster_idx_map[cname] = idxs
            dom_scores[cname] = round(float(eng[idxs].mean()), 3)
            if cname == "custom":
                custom_token_scores = sorted(
                    ([active_entries[i][1], round(float(eng[i]), 2), "custom"] for i in idxs),
                    key=lambda x: -x[1],
                )
    null_lift_p95, null_tok_p95 = _matched_vocab_null(M_w, M_t, cluster_idx_map)

    neut = dom_scores.get("neutral_control", 1.0)
    non_neut = {k_: v_ for k_, v_ in dom_scores.items() if k_ != "neutral_control"}
    if non_neut:
        raw_dom = max(non_neut, key=lambda k_: non_neut[k_])
        lift = round(non_neut[raw_dom] / max(neut, 1e-12), 2)
    else:
        raw_dom = "neutral_control"
        lift = 1.0
    sig_thresh = max(null_lift_p95, 1.25)
    dom = raw_dom if (non_neut and lift > sig_thresh) else "NO_SIGNIFICANT_DOMAIN"

    top_tokens = []
    seen_stems = set()
    for i in np.argsort(eng)[::-1]:
        cname, disp, _ = active_entries[int(i)]
        stem = _canonical_token_stem(disp)
        if stem in seen_stems:
            continue
        seen_stems.add(stem)
        top_tokens.append([disp, round(float(eng[int(i)]), 2), cname])
        if len(top_tokens) >= 12:
            break

    # Score special tokens using same unit-normalized projection against M_t
    top_special = []
    sp_rows = []
    sp_names = []
    for sp_name, tid in special_entries:
        r = row_map.get(tid)
        if r is not None and int(r.numel()) == hidden_dim and bool(torch.isfinite(r).all().item()):
            sp_rows.append(r.reshape(hidden_dim))
            sp_names.append(sp_name)
    if sp_rows:
        S_mat = torch.stack(sp_rows, dim=0) * final_norm.unsqueeze(0)
        S_u = S_mat / S_mat.norm(dim=1, keepdim=True).clamp(min=1e-8)
        sp_proj = S_u @ M_t
        sp_e = (sp_proj * sp_proj).sum(dim=1).numpy()
        # Normalize against mean raw unit energy of probe bank for interpretable ratio
        base_proj = M @ M_t
        base_mean = float((base_proj * base_proj).sum(dim=1).mean().item()) + 1e-12
        top_special = sorted(
            ([nm, round(float(val / base_mean), 2)] for nm, val in zip(sp_names, sp_e)),
            key=lambda x: -x[1],
        )[:5]

    return LoraVocabXrayResult(
        mode=mode,
        base_model=base_model,
        base_commit=remote_idx.resolved_commit if remote_idx is not None else None,
        unembed_key=unembed_key,
        module_used=module_used,
        layers_used=used_layers,
        n_tokens_probed=len(active_entries),
        anisotropy_ratio=round(anisotropy, 1),
        dominant_domain=dom,
        dominant_lift_vs_neutral=lift,
        raw_top_domain=raw_dom,
        null_domain_lift_p95=null_lift_p95,
        null_top_token_p95=null_tok_p95,
        experimental=True,
        domain_scores=dom_scores,
        top_tokens=top_tokens,
        top_special_tokens=top_special,
        custom_token_scores=custom_token_scores,
        streamed_mb=round(streamed_mb, 3),
    )


# ---------------------------------------------------------------------------
# 1. Single-Adapter Surgical Health & Vocabulary X-Ray (lora_hf)
# ---------------------------------------------------------------------------

def lora_hf(
    target: str,
    *,
    revision: str = "main",
    prefix: str = "",
    layers: list[int] | None = None,
    all_modules: bool = False,
    base: str | None = None,
    base_revision: str = "main",
    base_prefix: str = "",
    vocab_xray: bool = False,
    full_vocab: bool = False,
    extra_tokens: list[str] | None = None,
) -> LoraReport:
    """Run zero-download surgical health, rank-utilization, depth-energy, and optional vocab X-ray on a PEFT LoRA."""
    t0 = time.time()
    src = _LoraSource(target, revision=revision, prefix=prefix)
    peft_type, declared_r, lora_alpha, use_rslora, use_dora, cfg_base = _validate_adapter_config(src.config)
    warnings = list(src.warnings)

    inv, adapter_counts, chosen_adapter, non_layer_keys, vision_audio_keys, unrecognized_keys, has_dora_mag, inv_warn, all_adapters_inv, aux_lora_inv = (
        _parse_peft_inventory(src.tensor_names)
    )
    warnings.extend(inv_warn)

    # All dtype counts across the entire adapter header (0 tensor bytes!)
    dtype_counts: dict[str, int] = {}
    for k in src.tensor_names:
        dt, _, _ = src.get_meta(k)
        dtype_counts[dt] = dtype_counts.get(dt, 0) + 1

    all_layers = sorted(inv.keys())
    all_mod_names = sorted({m for lmap in inv.values() for m in lmap.keys()})

    if not all_layers or not all_mod_names:
        inv_issues = ["INVALID_ADAPTER(no_layer_lora_tensors_found)"]
        if unrecognized_keys:
            inv_issues.append(f"UNRECOGNIZED_TENSOR_KEYS({len(unrecognized_keys)}_keys)")
        return LoraReport(
            target=target,
            verdict="INVALID_ADAPTER",
            base_model=base or cfg_base,
            peft_type=peft_type,
            declared_r=declared_r,
            lora_alpha=lora_alpha,
            use_rslora=use_rslora,
            use_dora=use_dora,
            effective_scale=_compute_effective_scale(declared_r, lora_alpha, use_rslora),
            n_layers_total=0,
            n_layers_sampled=0,
            target_modules=all_mod_names,
            module_dtypes=dtype_counts,
            has_dora_magnitude=has_dora_mag,
            mean_effective_rank=None,
            mean_rank_utilization_pct=None,
            wasted_rank_pct=None,
            mean_stable_rank=None,
            mean_top1_energy_pct=None,
            depth_energy_pct=None,
            dead_module_count=0,
            sampled_module_count=0,
            a0_seed_fingerprint=None,
            issue_tags=inv_issues,
            target_commit=src.resolved_commit,
            coverage={
                "source_kind": src.kind,
                "adapter_name": chosen_adapter,
                "non_layer_lora_keys": len(non_layer_keys),
                "vision_audio_keys_skipped": len(vision_audio_keys),
                "unrecognized_keys": unrecognized_keys,
                "warnings": warnings,
                "streamed_mb": 0.0,
            },
            elapsed_sec=round(time.time() - t0, 2),
        )

    # Select modules to stream (default: core residual/output modules if present, else all present modules)
    if all_modules:
        selected_mods = list(all_mod_names)
    else:
        core_present = [m for m in _CORE_LORA_MODULES if m in all_mod_names]
        selected_mods = core_present if core_present else list(all_mod_names)

    # Select layers to stream
    if layers is not None:
        sampled_layers = [l for l in sorted(set(layers)) if l in inv]
        missing_req = [l for l in sorted(set(layers)) if l not in inv]
        if missing_req:
            warnings.append(f"Requested layers not found in adapter: {missing_req}")
    elif all_modules:
        sampled_layers = list(all_layers)
    else:
        # Estimate total B byte budget for selected_mods across all layers; sample up to 16 if > 48 MB
        est_b_bytes = 0
        for l in all_layers:
            for m in selected_mods:
                bk = inv[l].get(m, {}).get("B")
                if bk:
                    est_b_bytes += src.get_meta(bk)[2]
        if len(all_layers) <= 40 and est_b_bytes <= 48 * 1024 * 1024:
            sampled_layers = list(all_layers)
        else:
            sampled_layers = _pick_even_layers(all_layers, 16)
            warnings.append(
                f"Large adapter ({est_b_bytes / (1024 * 1024):.1f} MB across {len(all_layers)} layers); "
                f"sampled {len(sampled_layers)} evenly spaced layers (pass --layers to override)."
            )

    if not sampled_layers:
        raise ValueError(f"None of the requested layers {layers} exist in adapter {target!r} (available: {all_layers[0]}..{all_layers[-1]})")

    # Whole-header pairing & shape audit across ALL adapter namespaces, ALL layers, AND ALL non-layer/vision LoRA pairs!
    issues: list[str] = []
    unpaired_count = 0
    inferred_ranks: set[int] = set()
    valid_all_pairs: set[tuple[int, str]] = set()
    other_adapter_keys: list[str] = []
    aux_valid_pairs: list[tuple[str, str, str, str]] = []  # (adp, mod_path, ak, bk)

    def _audit_lora_entry(label: str, entry: dict[str, str], *, is_primary_layer: bool = False) -> bool:
        nonlocal unpaired_count
        ak = entry.get("A")
        bk = entry.get("B")
        mk = entry.get("mag")
        abk = entry.get("A_bias")
        bbk = entry.get("B_bias")
        if bk is None or ak is None:
            unpaired_count += 1
            return False
        _, sh_a, _ = src.get_meta(ak)
        _, sh_b, _ = src.get_meta(bk)
        if len(sh_a) != 2 or len(sh_b) != 2 or sh_a[0] <= 0 or sh_a[1] <= 0 or sh_b[0] <= 0 or sh_b[1] <= 0:
            issues.append(f"SHAPE_MISMATCH({label}: invalid_shape A={sh_a} B={sh_b})")
            return False
        if sh_a[0] != sh_b[1]:
            issues.append(f"SHAPE_MISMATCH({label}: rank_mismatch A={sh_a} vs B={sh_b})")
            return False
        if mk is not None:
            _, sh_m, _ = src.get_meta(mk)
            if len(sh_m) != 1 or sh_m[0] != sh_b[0]:
                issues.append(f"SHAPE_MISMATCH({label}: dora_mag={sh_m} vs B_out={sh_b[0]})")
                return False
        if abk is not None:
            _, sh_ab, _ = src.get_meta(abk)
            if len(sh_ab) != 1 or sh_ab[0] != sh_a[0]:
                issues.append(f"SHAPE_MISMATCH({label}: lora_A_bias={sh_ab} vs r={sh_a[0]})")
                return False
        if bbk is not None:
            _, sh_bb, _ = src.get_meta(bbk)
            if len(sh_bb) != 1 or sh_bb[0] != sh_b[0]:
                issues.append(f"SHAPE_MISMATCH({label}: lora_B_bias={sh_bb} vs B_out={sh_b[0]})")
                return False
        if is_primary_layer:
            inferred_ranks.add(int(sh_b[1]))
        return True

    for adp_name, lmap in sorted(all_adapters_inv.items()):
        for l in sorted(lmap.keys()):
            for m, entry in sorted(lmap[l].items()):
                is_prim = adp_name == chosen_adapter
                ok = _audit_lora_entry(
                    f"L{l}.{m}" if is_prim else f"{adp_name}:L{l}.{m}",
                    entry,
                    is_primary_layer=is_prim,
                )
                if is_prim and ok:
                    valid_all_pairs.add((l, m))
                elif not is_prim:
                    other_adapter_keys.extend(entry.values())

    for adp_name, m_map in sorted(aux_lora_inv.items()):
        for mp, entry in sorted(m_map.items()):
            ok = _audit_lora_entry(f"{adp_name}:{mp}", entry, is_primary_layer=False)
            if ok:
                aux_valid_pairs.append((adp_name, mp, entry["A"], entry["B"]))

    # Flag any modules_to_save / full-weight / unrecognized non-LoRA tensor keys (never silently drop!)
    modules_to_save_keys = [
        k for k in unrecognized_keys
        if "modules_to_save" in k.lower()
        or any(tok in k.lower() for tok in ("lm_head", "embed_tokens", "wte", "classifier", "score", "norm", "mtp."))
    ]
    other_unrecognized_keys = [k for k in unrecognized_keys if k not in set(modules_to_save_keys)]
    if modules_to_save_keys:
        issues.append(f"MODULES_TO_SAVE_FULL_WEIGHTS({len(modules_to_save_keys)}_keys)")
        warnings.append(
            f"Adapter ships {len(modules_to_save_keys)} non-LoRA full-weight / modules_to_save tensor(s) "
            f"(e.g. {modules_to_save_keys[0]}), which bypass low-rank LoRA constraints."
        )
    if other_unrecognized_keys:
        issues.append(f"UNRECOGNIZED_TENSOR_KEYS({len(other_unrecognized_keys)}_keys)")
        warnings.append(
            f"Adapter contains {len(other_unrecognized_keys)} unrecognized non-LoRA tensor key(s) "
            f"(e.g. {other_unrecognized_keys[0]})."
        )

    keys_to_fetch: list[str] = []
    b_keys_map: dict[tuple[int, str], str] = {}
    a_keys_meta: dict[tuple[int, str], tuple[str, list[int]]] = {}
    mag_keys: list[str] = []
    bias_keys: list[str] = []

    for l in sampled_layers:
        for m in selected_mods:
            if (l, m) not in valid_all_pairs:
                continue
            entry = inv[l][m]
            ak = entry["A"]
            bk = entry["B"]
            _, sh_a, _ = src.get_meta(ak)
            b_keys_map[(l, m)] = bk
            a_keys_meta[(l, m)] = (ak, sh_a)
            keys_to_fetch.append(bk)
            if all_modules:
                keys_to_fetch.append(ak)
            if "mag" in entry:
                mag_keys.append(entry["mag"])
            if "A_bias" in entry:
                bias_keys.append(entry["A_bias"])
            if "B_bias" in entry:
                bias_keys.append(entry["B_bias"])

    # Pick mid-layer A probe module for A_0 initialization SimHash fingerprint (+ default A-side NaN/dead check)
    a_probe_mod: str | None = None
    for cand_m in ("v_proj", "k_proj", "q_proj", "o_proj"):
        if any((l, cand_m) in a_keys_meta for l in sampled_layers):
            a_probe_mod = cand_m
            break
    if a_probe_mod is None and a_keys_meta:
        a_probe_mod = min(
            {m for _, m in a_keys_meta},
            key=lambda m: min(a_keys_meta[(l, m)][1][1] for l, mm in a_keys_meta if mm == m),
        )
    a_probe_keys: list[tuple[int, str, str]] = []
    if a_probe_mod is not None:
        a_layers = sorted(l for l, m in a_keys_meta if m == a_probe_mod)
        pick_a = sorted({a_layers[0], a_layers[len(a_layers) // 2], a_layers[-1]})
        for l in pick_a:
            ak = a_keys_meta[(l, a_probe_mod)][0]
            a_probe_keys.append((l, a_probe_mod, ak))
            if not all_modules:
                keys_to_fetch.append(ak)

    # Under --all-modules, fetch EVERY tensor across all namespaces, non-layer LoRAs, vision/audio LoRAs, and extra keys!
    if all_modules:
        keys_to_fetch.extend(mag_keys)
        keys_to_fetch.extend(bias_keys)
        keys_to_fetch.extend(non_layer_keys)
        keys_to_fetch.extend(vision_audio_keys)
        keys_to_fetch.extend(other_adapter_keys)
        for uk in unrecognized_keys:
            dt_u, _, nb_u = src.get_meta(uk)
            if dt_u in _ST_DTYPES and (src._is_local or nb_u <= 256 * 1024 * 1024):
                keys_to_fetch.append(uk)
    else:
        for mk in mag_keys[:3]:
            keys_to_fetch.append(mk)
        # On local files, also check finiteness of compact unrecognized/modules_to_save keys (zero network cost)
        if src._is_local and unrecognized_keys:
            extra_budget = 128 * 1024 * 1024
            used_extra = 0
            for uk in unrecognized_keys:
                dt_u, _, nb_u = src.get_meta(uk)
                if dt_u in _ST_DTYPES and used_extra + nb_u <= extra_budget:
                    keys_to_fetch.append(uk)
                    used_extra += nb_u

    if declared_r is None and len(inferred_ranks) == 1:
        declared_r = next(iter(inferred_ranks))
    elif declared_r is not None and inferred_ranks and declared_r not in inferred_ranks and not src.config.get("rank_pattern"):
        warnings.append(f"Declared config r={declared_r} differs from tensor ranks {sorted(inferred_ranks)}.")

    eff_scale = _compute_effective_scale(declared_r, lora_alpha, use_rslora)
    has_scale_patterns = bool(src.config.get("alpha_pattern") or src.config.get("rank_pattern"))
    if has_scale_patterns:
        warnings.append("Adapter defines per-module alpha_pattern and/or rank_pattern overrides.")

    if not b_keys_map and issues:
        return LoraReport(
            target=target,
            verdict="INVALID_ADAPTER",
            base_model=base or cfg_base,
            peft_type=peft_type,
            declared_r=declared_r,
            lora_alpha=lora_alpha,
            use_rslora=use_rslora,
            use_dora=use_dora,
            effective_scale=eff_scale,
            n_layers_total=len(all_layers),
            n_layers_sampled=len(sampled_layers),
            target_modules=all_mod_names,
            module_dtypes=dtype_counts,
            has_dora_magnitude=has_dora_mag,
            mean_effective_rank=None,
            mean_rank_utilization_pct=None,
            wasted_rank_pct=None,
            mean_stable_rank=None,
            mean_top1_energy_pct=None,
            depth_energy_pct=None,
            dead_module_count=0,
            sampled_module_count=0,
            a0_seed_fingerprint=None,
            issue_tags=issues[:10],
            target_commit=src.resolved_commit,
            coverage={
                "source_kind": src.kind,
                "adapter_name": chosen_adapter,
                "unpaired_modules": unpaired_count,
                "unrecognized_keys": unrecognized_keys,
                "modules_to_save_keys": modules_to_save_keys,
                "warnings": warnings,
                "streamed_mb": 0.0,
            },
            elapsed_sec=round(time.time() - t0, 2),
        )

    if not b_keys_map:
        return LoraReport(
            target=target,
            verdict="INVALID_ADAPTER",
            base_model=base or cfg_base,
            peft_type=peft_type,
            declared_r=declared_r,
            lora_alpha=lora_alpha,
            use_rslora=use_rslora,
            use_dora=use_dora,
            effective_scale=eff_scale,
            n_layers_total=len(all_layers),
            n_layers_sampled=len(sampled_layers),
            target_modules=all_mod_names,
            module_dtypes=dtype_counts,
            has_dora_magnitude=has_dora_mag,
            mean_effective_rank=None,
            mean_rank_utilization_pct=None,
            wasted_rank_pct=None,
            mean_stable_rank=None,
            mean_top1_energy_pct=None,
            depth_energy_pct=None,
            dead_module_count=0,
            sampled_module_count=0,
            a0_seed_fingerprint=None,
            issue_tags=["INCOMPLETE_LORA_PAIR(no_paired_A_B_tensors)"],
            target_commit=src.resolved_commit,
            coverage={
                "source_kind": src.kind,
                "adapter_name": chosen_adapter,
                "unpaired_modules": unpaired_count,
                "unrecognized_keys": unrecognized_keys,
                "modules_to_save_keys": modules_to_save_keys,
                "warnings": warnings,
                "streamed_mb": 0.0,
            },
            elapsed_sec=round(time.time() - t0, 2),
        )

    fetched, streamed_mb = src.fetch_tensors(keys_to_fetch)

    # Check non-finite on ALL fetched tensors FIRST (B, A, DoRA magnitude, biases, and extra keys!)
    non_finite_keys = [k for k, t in fetched.items() if not bool(torch.isfinite(t).all().item())]
    if non_finite_keys:
        issues.insert(0, "NON_FINITE_WEIGHTS")
        return LoraReport(
            target=target,
            verdict="NON_FINITE_WEIGHTS",
            base_model=base or cfg_base,
            peft_type=peft_type,
            declared_r=declared_r,
            lora_alpha=lora_alpha,
            use_rslora=use_rslora,
            use_dora=use_dora,
            effective_scale=eff_scale,
            n_layers_total=len(all_layers),
            n_layers_sampled=len(sampled_layers),
            target_modules=all_mod_names,
            module_dtypes=dtype_counts,
            has_dora_magnitude=has_dora_mag,
            mean_effective_rank=None,
            mean_rank_utilization_pct=None,
            wasted_rank_pct=None,
            mean_stable_rank=None,
            mean_top1_energy_pct=None,
            depth_energy_pct=None,
            dead_module_count=0,
            sampled_module_count=len(b_keys_map),
            a0_seed_fingerprint=None,
            issue_tags=issues[:10],
            notes=[f"Non-finite weights detected in {len(non_finite_keys)} tensor(s), e.g. {non_finite_keys[0]}"],
            target_commit=src.resolved_commit,
            coverage={
                "source_kind": src.kind,
                "adapter_name": chosen_adapter,
                "modules_streamed": selected_mods,
                "unpaired_modules": unpaired_count,
                "unrecognized_keys": unrecognized_keys,
                "modules_to_save_keys": modules_to_save_keys,
                "warnings": warnings,
                "streamed_mb": round(streamed_mb, 3),
            },
            elapsed_sec=round(time.time() - t0, 2),
        )

    # Compute A_0 SimHash fingerprint from mid-layer sampled A and check ALL fetched A matrices for deadness
    a0_fp: str | None = None
    a0_key: str | None = None
    a0_shape: list[int] | None = None
    fetched_a_keys = [ak for ak, _ in a_keys_meta.values() if ak in fetched]
    dead_a_count = sum(1 for ak in fetched_a_keys if float(fetched[ak].float().norm().item()) <= 1e-12)
    if fetched_a_keys:
        if dead_a_count == len(fetched_a_keys):
            issues.append("DEAD_LORA_A_WEIGHTS")
        elif dead_a_count > 0:
            issues.append("PARTIAL_DEAD_A_WEIGHTS")
    if a_probe_keys:
        _, _, mid_ak = a_probe_keys[len(a_probe_keys) // 2]
        a0_t = fetched[mid_ak]
        a0_fp = _compute_a0_fingerprint(a0_t)
        a0_key = mid_ak
        a0_shape = list(a0_t.shape)

    # Analyze every sampled pair: exact factorization-invariant DeltaW QR when A is fetched (--all-modules),
    # otherwise B-factor spectrum (explicitly tagged in coverage["erank_basis"]).
    use_exact_qr = all(a_keys_meta[pair][0] in fetched for pair in b_keys_map)
    erank_basis = "delta_w_exact_qr" if use_exact_qr else "b_factor_only"
    stats_by_pair: dict[tuple[int, str], dict[str, Any]] = {}
    for (l, m), bk in b_keys_map.items():
        if use_exact_qr:
            ak = a_keys_meta[(l, m)][0]
            st = analyze_lora_delta_qr(fetched[ak], fetched[bk])
        else:
            st = analyze_lora_b_matrix(fetched[bk])
        stats_by_pair[(l, m)] = st

    # Aggregate per-module stats
    mod_records: list[LoraModuleStats] = []
    all_eranks: list[float] = []
    all_sranks: list[float] = []
    all_utils: list[float] = []
    all_top1s: list[float] = []
    dead_total = 0

    for m in selected_mods:
        m_pairs = [(l, stats_by_pair[(l, m)]) for l in sampled_layers if (l, m) in stats_by_pair]
        if not m_pairs:
            continue
        ranks_m = sorted({int(st["r"]) for _, st in m_pairs})
        out_dim = int(m_pairs[0][1]["d_out"])
        in_dim = int(a_keys_meta[(m_pairs[0][0], m)][1][1]) if (m_pairs[0][0], m) in a_keys_meta else None
        dtypes_m = sorted({src.get_meta(b_keys_map[(l, m)])[0] for l, _ in m_pairs})
        dead_m = sum(1 for _, st in m_pairs if st["is_dead"])
        dead_total += dead_m
        live = [st for _, st in m_pairs if not st["is_dead"]]
        if live:
            m_er = float(np.mean([st["erank"] for st in live]))
            min_er = float(np.min([st["erank"] for st in live]))
            m_sr = float(np.mean([st["srank"] for st in live]))
            m_ut = float(np.mean([st["utilization"] * 100.0 for st in live]))
            m_t1 = float(np.mean([st["top1_e"] * 100.0 for st in live]))
            m_t4 = float(np.mean([st["top4_e"] * 100.0 for st in live]))
            m_bn = float(np.mean([st["frob_norm"] for st in live]))
            all_eranks.extend(st["erank"] for st in live)
            all_sranks.extend(st["srank"] for st in live)
            all_utils.extend(st["utilization"] * 100.0 for st in live)
            all_top1s.extend(st["top1_e"] * 100.0 for st in live)
        else:
            m_er = min_er = m_sr = m_ut = m_t1 = m_t4 = m_bn = 0.0
        total_for_m = sum(1 for l in all_layers if m in inv[l] and "B" in inv[l][m])
        mod_records.append(
            LoraModuleStats(
                module=m,
                n_layers_total=total_for_m,
                n_layers_sampled=len(m_pairs),
                declared_ranks=ranks_m,
                out_dim=out_dim,
                in_dim=in_dim,
                mean_erank=round(m_er, 2),
                min_erank=round(min_er, 2),
                mean_srank=round(m_sr, 2),
                mean_utilization_pct=round(m_ut, 1),
                mean_top1_energy_pct=round(m_t1, 1),
                mean_top4_energy_pct=round(m_t4, 1),
                mean_b_norm=round(m_bn, 5),
                dead_layers=dead_m,
                dtypes=dtypes_m,
            )
        )

    # Aggregate per-layer energy curve (normalize each module's squared frob across layers so modules weight equally!)
    mod_energy_sum: dict[str, float] = {}
    for m in selected_mods:
        mod_energy_sum[m] = sum(
            stats_by_pair[(l, m)]["frob_norm"] ** 2
            for l in sampled_layers
            if (l, m) in stats_by_pair
        )

    layer_energies: dict[int, float] = {}
    for l in sampled_layers:
        e_l = 0.0
        cnt = 0
        for m in selected_mods:
            if (l, m) in stats_by_pair and mod_energy_sum.get(m, 0.0) > 1e-24:
                e_l += (stats_by_pair[(l, m)]["frob_norm"] ** 2) / mod_energy_sum[m]
                cnt += 1
        layer_energies[l] = e_l / max(cnt, 1)
    tot_layer_e = sum(layer_energies.values())

    layer_records: list[LoraLayerRecord] = []
    for l in sampled_layers:
        l_mods = [m for m in selected_mods if (l, m) in stats_by_pair]
        if not l_mods:
            continue
        l_stats = [stats_by_pair[(l, m)] for m in l_mods]
        l_dead = sum(1 for st in l_stats if st["is_dead"])
        l_live = [st for st in l_stats if not st["is_dead"]]
        share = (100.0 * layer_energies[l] / tot_layer_e) if tot_layer_e > 1e-24 else 0.0
        layer_records.append(
            LoraLayerRecord(
                layer=l,
                modules_sampled=l_mods,
                energy_share_pct=round(share, 2),
                mean_erank=round(float(np.mean([st["erank"] for st in l_live])), 2) if l_live else 0.0,
                mean_utilization_pct=round(float(np.mean([st["utilization"] * 100.0 for st in l_live])), 1) if l_live else 0.0,
                max_top1_energy_pct=round(float(np.max([st["top1_e"] * 100.0 for st in l_live])), 1) if l_live else 0.0,
                dead_modules=l_dead,
            )
        )

    depth_energy_pct: dict[str, float] | None = None
    if tot_layer_e > 1e-24 and len(layer_records) >= 3:
        n_lr = len(layer_records)
        t1 = max(1, n_lr // 3)
        t2 = max(t1 + 1, (2 * n_lr) // 3)
        e_early = sum(r.energy_share_pct for r in layer_records[:t1])
        e_mid = sum(r.energy_share_pct for r in layer_records[t1:t2])
        e_late = sum(r.energy_share_pct for r in layer_records[t2:])
        s_all = max(e_early + e_mid + e_late, 1e-9)
        depth_energy_pct = {
            "early": round(100.0 * e_early / s_all, 1),
            "mid": round(100.0 * e_mid / s_all, 1),
            "late": round(100.0 * e_late / s_all, 1),
        }

    sampled_total = len(stats_by_pair)
    mean_er = round(float(np.mean(all_eranks)), 2) if all_eranks else 0.0
    mean_sr = round(float(np.mean(all_sranks)), 2) if all_sranks else 0.0
    mean_ut = round(float(np.mean(all_utils)), 1) if all_utils else 0.0
    wasted_pct = round(max(0.0, 100.0 - mean_ut), 1) if all_utils else 100.0
    mean_t1 = round(float(np.mean(all_top1s)), 1) if all_top1s else 0.0

    if unpaired_count > 0:
        issues.append(f"INCOMPLETE_LORA_PAIR({unpaired_count}_unpaired_modules)")
        warnings.append(f"{unpaired_count} module entries in adapter header lacked a matching lora_A/lora_B pair.")

    # Check deadness on fetched non-layer/vision LoRA pairs and secondary adapter pairs too!
    dead_aux_pairs = 0
    for adp_name, mp, ak, bk in aux_valid_pairs:
        if ak in fetched and bk in fetched:
            if float(fetched[ak].float().norm().item()) <= 1e-12 or float(fetched[bk].float().norm().item()) <= 1e-12:
                dead_aux_pairs += 1
    for adp_name, lmap in sorted(all_adapters_inv.items()):
        if adp_name == chosen_adapter:
            continue
        for l in sorted(lmap.keys()):
            for m, entry in sorted(lmap[l].items()):
                ak_o, bk_o = entry.get("A"), entry.get("B")
                if ak_o in fetched and bk_o in fetched:
                    if float(fetched[ak_o].float().norm().item()) <= 1e-12 or float(fetched[bk_o].float().norm().item()) <= 1e-12:
                        dead_aux_pairs += 1
    if dead_aux_pairs > 0:
        issues.append(f"PARTIAL_DEAD_AUX_LORA({dead_aux_pairs}_pairs)")
        warnings.append(f"{dead_aux_pairs} fetched auxiliary or secondary-namespace LoRA pair(s) have zero A or B weights.")

    # Under --all-modules, if any tensor in the safetensors file could not be read, never exit clean!
    unread_keys = sorted(set(src.tensor_names) - set(fetched.keys()))
    if all_modules and layers is None and unread_keys:
        issues.append(f"UNVERIFIED_TENSORS_IN_FULL_AUDIT({len(unread_keys)}_keys)")
        warnings.append(
            f"--all-modules could not verify {len(unread_keys)} tensor(s) (e.g. {unread_keys[0]})."
        )

    # Verdict classification (integrity defects FIRST! Reserve RANK_COLLAPSED_LORA for true near-rank-1 collapse,
    # NOT low relative utilization at high rank like r=64; and distinguish full vs sampled clean verdicts!)
    notes: list[str] = []
    max_r = max(inferred_ranks) if inferred_ranks else (declared_r or 0)
    severe_rank_collapse = bool(max_r >= 4 and (mean_t1 > 90.0 or mean_er <= 1.5))
    full_adapter_checked = bool(
        not unread_keys
        and len(adapter_counts) <= 1
    )

    if any(t.startswith(("SHAPE_MISMATCH", "INCOMPLETE_LORA_PAIR")) for t in issues):
        verdict = "INVALID_ADAPTER"
    elif dead_total == sampled_total or "DEAD_LORA_A_WEIGHTS" in issues:
        verdict = "DEAD_OR_UNTRAINED_LORA"
        if "DEAD_OR_UNTRAINED_LORA" not in issues:
            issues.append("DEAD_OR_UNTRAINED_LORA")
        notes.append("All sampled LoRA B (or A) tensors are zero; adapter produces zero weight delta.")
    elif dead_total > 0 or dead_aux_pairs > 0 or "PARTIAL_DEAD_A_WEIGHTS" in issues:
        if "PARTIAL_DEAD_LAYERS" not in issues:
            issues.append("PARTIAL_DEAD_LAYERS")
        if severe_rank_collapse:
            verdict = "RANK_COLLAPSED_LORA"
            issues.append("RANK_COLLAPSED_LORA")
        else:
            verdict = "PARTIAL_DEAD_ADAPTER"
        notes.append(
            f"{dead_total}/{sampled_total} sampled lora_B, {dead_a_count}/{len(fetched_a_keys)} fetched lora_A, "
            f"and {dead_aux_pairs} auxiliary LoRA pair(s) are zero."
        )
    elif severe_rank_collapse:
        verdict = "RANK_COLLAPSED_LORA"
        issues.append("RANK_COLLAPSED_LORA")
        notes.append(
            f"Severe rank collapse: mean effective rank is {mean_er:.2f} / r={max_r} "
            f"(top-1 singular energy {mean_t1:.1f}%)."
        )
    elif any(
        t.startswith(("MODULES_TO_SAVE_FULL_WEIGHTS", "UNRECOGNIZED_TENSOR_KEYS", "UNVERIFIED_TENSORS_IN_FULL_AUDIT"))
        for t in issues
    ):
        verdict = "UNSCANNED_FULL_WEIGHTS_OR_EXTRA_KEYS"
        notes.append(
            f"Adapter includes {len(unrecognized_keys)} non-LoRA / full-weight tensor key(s) or unverified tensors."
        )
    else:
        verdict = "HEALTHY_ADAPTER" if full_adapter_checked else "NO_ISSUES_IN_SAMPLE"
        if max_r >= 16 and mean_ut < 40.0:
            notes.append(
                f"Low rank utilization (informational): mean effective rank {mean_er:.1f} / r={max_r} "
                f"({wasted_pct:.1f}% unused rank capacity)."
            )
    if erank_basis == "b_factor_only":
        notes.append("Effective rank computed on B factor only (pass --all-modules for exact DeltaW=BA QR spectrum and full-adapter audit).")

    # Optional experimental --vocab-xray (zero-inference late-layer B -> whitened base lm_head)
    xray_res: LoraVocabXrayResult | None = None
    if vocab_xray or full_vocab:
        eff_base = base or cfg_base
        if not eff_base:
            xray_res = LoraVocabXrayResult(
                mode="full_vocab" if full_vocab else "domain_clusters",
                base_model="",
                base_commit=None,
                unembed_key=None,
                module_used=None,
                skipped_reason="no --base specified and adapter_config.json has no base_model_name_or_path",
            )
        else:
            # Prefer late-layer down_proj.B (strongest semantic readout), fallback to o_proj.B
            xray_mod: str | None = None
            for cand_m in ("down_proj", "o_proj"):
                if any((l, cand_m) in b_keys_map and not stats_by_pair[(l, cand_m)]["is_dead"] for l in sampled_layers):
                    xray_mod = cand_m
                    break
            if xray_mod is None:
                xray_res = LoraVocabXrayResult(
                    mode="full_vocab" if full_vocab else "domain_clusters",
                    base_model=eff_base,
                    base_commit=None,
                    unembed_key=None,
                    module_used=None,
                    skipped_reason="no non-dead down_proj or o_proj B matrices available for residual-stream vocabulary X-ray",
                )
            else:
                avail_l = sorted(
                    l for l in sampled_layers if (l, xray_mod) in b_keys_map and not stats_by_pair[(l, xray_mod)]["is_dead"]
                )
                # Top 35% late layers (at least 1, up to 10)
                n_late = max(1, min(10, int(math.ceil(0.35 * len(avail_l)))))
                late_ls = avail_l[-n_late:]
                late_b = {l: fetched[b_keys_map[(l, xray_mod)]] for l in late_ls}
                try:
                    xray_res = _run_lora_vocab_xray(
                        late_b,
                        xray_mod,
                        eff_base,
                        base_revision=base_revision,
                        base_prefix=base_prefix,
                        full_vocab=full_vocab,
                        extra_tokens=extra_tokens,
                    )
                except RuntimeError as exc:
                    # Keep immutable HF commit conflicts strictly fatal; skip other transient/base errors cleanly
                    if "Conflicting HF repo commit" in str(exc):
                        raise
                    xray_res = LoraVocabXrayResult(
                        mode="full_vocab" if full_vocab else "domain_clusters",
                        base_model=eff_base,
                        base_commit=None,
                        unembed_key=None,
                        module_used=xray_mod,
                        layers_used=late_ls,
                        skipped_reason=f"base model fetch failed: {exc}",
                    )
                except (
                    urllib.error.URLError,
                    http.client.HTTPException,
                    FileNotFoundError,
                    OSError,
                    ValueError,
                    KeyError,
                ) as exc:
                    xray_res = LoraVocabXrayResult(
                        mode="full_vocab" if full_vocab else "domain_clusters",
                        base_model=eff_base,
                        base_commit=None,
                        unembed_key=None,
                        module_used=xray_mod,
                        layers_used=late_ls,
                        skipped_reason=f"base model unavailable ({type(exc).__name__}): {exc}",
                    )
                streamed_mb += xray_res.streamed_mb
                if xray_res.skipped_reason and "non-finite" in xray_res.skipped_reason.lower():
                    issues.append("NON_FINITE_BASE_WEIGHTS")
                    if verdict in ("HEALTHY_ADAPTER", "NO_ISSUES_IN_SAMPLE"):
                        verdict = "NON_FINITE_BASE_WEIGHTS"

    return LoraReport(
        target=target,
        verdict=verdict,
        base_model=base or cfg_base,
        peft_type=peft_type,
        declared_r=declared_r,
        lora_alpha=lora_alpha,
        use_rslora=use_rslora,
        use_dora=use_dora,
        effective_scale=round(eff_scale, 4) if eff_scale is not None else None,
        n_layers_total=len(all_layers),
        n_layers_sampled=len(sampled_layers),
        target_modules=all_mod_names,
        module_dtypes=dtype_counts,
        has_dora_magnitude=has_dora_mag,
        mean_effective_rank=mean_er,
        mean_rank_utilization_pct=mean_ut,
        wasted_rank_pct=wasted_pct,
        mean_stable_rank=mean_sr,
        mean_top1_energy_pct=mean_t1,
        depth_energy_pct=depth_energy_pct,
        dead_module_count=dead_total,
        sampled_module_count=sampled_total,
        a0_seed_fingerprint=a0_fp,
        a0_probe_key=a0_key,
        a0_probe_shape=a0_shape,
        modules=mod_records,
        layers=layer_records,
        vocab_xray=xray_res,
        issue_tags=issues,
        notes=notes,
        target_commit=src.resolved_commit,
        coverage={
            "source_kind": src.kind,
            "adapter_name": chosen_adapter,
            "modules_streamed": selected_mods,
            "tensors_checked": len(fetched),
            "tensors_total": len(src.tensor_names),
            "full_adapter_checked": full_adapter_checked,
            "b_tensors_checked": len(b_keys_map),
            "a_tensors_checked": len(fetched_a_keys),
            "erank_basis": erank_basis,
            "a0_fingerprint_method": "sign_simhash_64bit",
            "has_scale_patterns": has_scale_patterns,
            "layers_sampled_indices": sampled_layers,
            "non_layer_lora_keys": len(non_layer_keys),
            "vision_audio_keys_skipped": len(vision_audio_keys),
            "unrecognized_keys": unrecognized_keys,
            "modules_to_save_keys": modules_to_save_keys,
            "unpaired_modules": unpaired_count,
            "vocab_xray_run": xray_res is not None and xray_res.skipped_reason is None,
            "warnings": warnings,
            "streamed_mb": round(streamed_mb, 3),
        },
        elapsed_sec=round(time.time() - t0, 2),
    )


# ---------------------------------------------------------------------------
# 2. Gauge-Invariant Cross-Rank / Cross-Precision Comparison (lora_compare_hf)
# ---------------------------------------------------------------------------

def _tensor_diff_metrics(X: torch.Tensor, Y: torch.Tensor) -> tuple[float, float, float, float]:
    """Return ``(max_abs_diff, tensor_rel_diff, max_row_rel_diff, direct_cos)`` in FP64."""
    Xf = X.detach().cpu().double()
    Yf = Y.detach().cpu().double()
    diff = Xf - Yf
    max_abs = float(diff.abs().max().item()) if diff.numel() > 0 else 0.0
    nx = float(Xf.norm().item())
    ny = float(Yf.norm().item())
    if nx <= 1e-12 and ny <= 1e-12:
        return max_abs, 0.0, 0.0, 1.0
    if nx <= 1e-12 or ny <= 1e-12:
        return max_abs, 1.0, 1.0, 0.0
    t_rel = float(diff.norm().item() / max(ny, nx, 1e-30))
    cos = max(-1.0, min(1.0, float((Xf * Yf).sum().item() / max(nx * ny, 1e-30))))
    if Xf.ndim >= 2:
        X2 = Xf.reshape(Xf.shape[0], -1)
        Y2 = Yf.reshape(Yf.shape[0], -1)
        d_rows = (X2 - Y2).norm(dim=1)
        r_den = torch.maximum(X2.norm(dim=1), Y2.norm(dim=1))
        active = r_den > 1e-12
        max_row_rel = float((d_rows[active] / r_den[active]).max().item()) if bool(active.any().item()) else 0.0
    else:
        max_row_rel = t_rel
    return max_abs, t_rel, max_row_rel, cos


def lora_compare_hf(
    target: str,
    vs: str,
    *,
    revision: str = "main",
    vs_revision: str | None = None,
    prefix: str = "",
    vs_prefix: str = "",
    layers: list[int] | None = None,
    all_modules: bool = False,
) -> LoraCompareReport:
    """Compare two PEFT LoRAs separating exact clones, A_0 PRNG seed collisions, and learned B B^T output subspaces."""
    t0 = time.time()
    eff_vs_rev = vs_revision if vs_revision is not None else "main"
    t_src = _LoraSource(target, revision=revision, prefix=prefix)
    v_src = _LoraSource(vs, revision=eff_vs_rev, prefix=vs_prefix)

    _, t_r, t_alpha, t_rslora, t_dora, t_base = _validate_adapter_config(t_src.config)
    _, v_r, v_alpha, v_rslora, v_dora, v_base = _validate_adapter_config(v_src.config)
    warnings = list(t_src.warnings) + [f"vs: {w}" for w in v_src.warnings]
    if t_base and v_base and t_base != v_base:
        warnings.append(f"Declared base_model_name_or_path differs: target={t_base!r} vs vs={v_base!r}.")

    t_inv, _, t_adp, t_non_layer, _, t_unrec, _, t_iw, t_all_inv, t_aux_inv = _parse_peft_inventory(t_src.tensor_names)
    v_inv, _, v_adp, v_non_layer, _, v_unrec, _, v_iw, v_all_inv, v_aux_inv = _parse_peft_inventory(v_src.tensor_names)
    warnings.extend(t_iw)
    warnings.extend(f"vs: {w}" for w in v_iw)

    shared_layers_all = sorted(set(t_inv.keys()) & set(v_inv.keys()))
    shared_mods_all = sorted(
        {m for l in shared_layers_all for m in (set(t_inv[l].keys()) & set(v_inv[l].keys()))}
    )

    # Whole-header structural equality checks for clone eligibility (0 extra tensor bytes!)
    same_key_set = set(t_src.tensor_names) == set(v_src.tensor_names)
    same_all_shapes = same_key_set and all(
        t_src.get_meta(k)[1] == v_src.get_meta(k)[1] for k in t_src.tensor_names
    )

    if not shared_layers_all or not shared_mods_all:
        return LoraCompareReport(
            target=target,
            vs=vs,
            verdict="INCOMPATIBLE_BASE_OR_SHAPES",
            target_r=t_r,
            vs_r=v_r,
            target_alpha=t_alpha,
            vs_alpha=v_alpha,
            target_base_model=t_base,
            vs_base_model=v_base,
            shared_modules=shared_mods_all,
            n_shared_layers_total=len(shared_layers_all),
            n_shared_layers_sampled=0,
            mean_raw_bbt_cos=None,
            mean_centered_bbt_cos=None,
            late_down_centered_bbt_cos=None,
            mean_max_principal_cos=None,
            a0_direct_cos=None,
            a0_subspace_overlap=None,
            a0_rel_diff=None,
            shared_seed_a0_detected=False,
            exact_weight_clone=False,
            b_direct_cos=None,
            b_rel_diff=None,
            issue_tags=["SHAPE_MISMATCH(no_shared_layers_or_modules)"],
            target_commit=t_src.resolved_commit,
            vs_commit=v_src.resolved_commit,
            coverage={
                "target_kind": t_src.kind,
                "vs_kind": v_src.kind,
                "warnings": warnings,
                "streamed_mb": 0.0,
            },
            elapsed_sec=round(time.time() - t0, 2),
        )

    if all_modules:
        selected_mods = list(shared_mods_all)
    else:
        core_shared = [m for m in _CORE_LORA_MODULES if m in shared_mods_all]
        selected_mods = core_shared if core_shared else list(shared_mods_all)

    if layers is not None:
        sampled_layers = [l for l in sorted(set(layers)) if l in shared_layers_all]
        if not sampled_layers:
            raise ValueError(f"None of requested layers {layers} are shared between {target!r} and {vs!r}")
    elif all_modules:
        sampled_layers = list(shared_layers_all)
    else:
        sampled_layers = _pick_even_layers(shared_layers_all, 12)

    # Check output-dimension compatibility across sampled (layer, module) pairs
    t_b_keys: dict[tuple[int, str], str] = {}
    v_b_keys: dict[tuple[int, str], str] = {}
    t_a_keys: dict[tuple[int, str], tuple[str, list[int]]] = {}
    v_a_keys: dict[tuple[int, str], tuple[str, list[int]]] = {}
    shape_issues: list[str] = []
    t_ranks_obs: set[int] = set()
    v_ranks_obs: set[int] = set()

    for l in sampled_layers:
        for m in selected_mods:
            te = t_inv[l].get(m) or {}
            ve = v_inv[l].get(m) or {}
            tbk, vbk = te.get("B"), ve.get("B")
            if not tbk or not vbk:
                continue
            _, t_sh, _ = t_src.get_meta(tbk)
            _, v_sh, _ = v_src.get_meta(vbk)
            if len(t_sh) != 2 or len(v_sh) != 2 or t_sh[0] <= 0 or t_sh[1] <= 0 or v_sh[0] <= 0 or v_sh[1] <= 0:
                shape_issues.append(f"SHAPE_MISMATCH(L{l}.{m}: invalid_B_shape {t_sh} vs {v_sh})")
                continue
            if t_sh[0] != v_sh[0]:
                shape_issues.append(f"SHAPE_MISMATCH(L{l}.{m}: out_dim {t_sh[0]} vs {v_sh[0]})")
                continue
            if te.get("A") and ve.get("A"):
                _, ta_sh, _ = t_src.get_meta(te["A"])
                _, va_sh, _ = v_src.get_meta(ve["A"])
                if len(ta_sh) != 2 or len(va_sh) != 2 or ta_sh[0] <= 0 or ta_sh[1] <= 0 or va_sh[0] <= 0 or va_sh[1] <= 0:
                    shape_issues.append(f"SHAPE_MISMATCH(L{l}.{m}: invalid_A_shape {ta_sh} vs {va_sh})")
                    continue
                if ta_sh[0] != t_sh[1] or va_sh[0] != v_sh[1]:
                    shape_issues.append(
                        f"SHAPE_MISMATCH(L{l}.{m}: internal_rank_mismatch target={ta_sh}/{t_sh} vs={va_sh}/{v_sh})"
                    )
                    continue
                if ta_sh[1] != va_sh[1]:
                    shape_issues.append(f"SHAPE_MISMATCH(L{l}.{m}: in_dim {ta_sh[1]} vs {va_sh[1]})")
                    continue
                t_a_keys[(l, m)] = (te["A"], ta_sh)
                v_a_keys[(l, m)] = (ve["A"], va_sh)
            elif te.get("A") or ve.get("A"):
                shape_issues.append(f"INCOMPLETE_LORA_PAIR(L{l}.{m}: missing_lora_A_on_one_side)")
                continue
            t_b_keys[(l, m)] = tbk
            v_b_keys[(l, m)] = vbk
            t_ranks_obs.add(int(t_sh[1]))
            v_ranks_obs.add(int(v_sh[1]))

    if t_r is None and len(t_ranks_obs) == 1:
        t_r = next(iter(t_ranks_obs))
    if v_r is None and len(v_ranks_obs) == 1:
        v_r = next(iter(v_ranks_obs))

    if shape_issues or not t_b_keys:
        if not shape_issues:
            shape_issues.append("SHAPE_MISMATCH(no_paired_B_tensors)")
        return LoraCompareReport(
            target=target,
            vs=vs,
            verdict="INCOMPATIBLE_BASE_OR_SHAPES",
            target_r=t_r,
            vs_r=v_r,
            target_alpha=t_alpha,
            vs_alpha=v_alpha,
            target_base_model=t_base,
            vs_base_model=v_base,
            shared_modules=selected_mods,
            n_shared_layers_total=len(shared_layers_all),
            n_shared_layers_sampled=len(sampled_layers),
            mean_raw_bbt_cos=None,
            mean_centered_bbt_cos=None,
            late_down_centered_bbt_cos=None,
            mean_max_principal_cos=None,
            a0_direct_cos=None,
            a0_subspace_overlap=None,
            a0_rel_diff=None,
            shared_seed_a0_detected=False,
            exact_weight_clone=False,
            b_direct_cos=None,
            b_rel_diff=None,
            issue_tags=shape_issues[:10],
            target_commit=t_src.resolved_commit,
            vs_commit=v_src.resolved_commit,
            coverage={
                "target_kind": t_src.kind,
                "vs_kind": v_src.kind,
                "warnings": warnings,
                "streamed_mb": 0.0,
            },
            elapsed_sec=round(time.time() - t0, 2),
        )

    # Pick A pairs to compare: ALL shared A pairs under --all-modules, else up to 2 compact shared A matrices
    a_pairs_to_fetch: list[tuple[int, str, str, str]] = []
    extra_pairs_to_fetch: list[tuple[str, str]] = []
    if all_modules:
        for (l, m) in sorted(t_a_keys.keys()):
            a_pairs_to_fetch.append((l, m, t_a_keys[(l, m)][0], v_a_keys[(l, m)][0]))
        # Also include every remaining shared tensor (DoRA mag, biases, non_layer, unrecognized)
        already_t = set(t_b_keys.values()) | {x[2] for x in a_pairs_to_fetch}
        already_v = set(v_b_keys.values()) | {x[3] for x in a_pairs_to_fetch}
        for k in sorted(set(t_src.tensor_names) & set(v_src.tensor_names)):
            if k in already_t or k in already_v:
                continue
            dt_t, sh_t, _ = t_src.get_meta(k)
            dt_v, sh_v, _ = v_src.get_meta(k)
            if dt_t in _ST_DTYPES and dt_v in _ST_DTYPES and sh_t == sh_v:
                extra_pairs_to_fetch.append((k, k))
    else:
        a_probe_mod: str | None = None
        for cand_m in ("v_proj", "k_proj", "q_proj", "o_proj"):
            if any((l, cand_m) in t_a_keys for l in sampled_layers):
                a_probe_mod = cand_m
                break
        if a_probe_mod is None and t_a_keys:
            a_probe_mod = min(
                {m for _, m in t_a_keys},
                key=lambda m: min(t_a_keys[(l, m)][1][1] for l, mm in t_a_keys if mm == m),
            )
        if a_probe_mod is not None:
            a_ls = sorted(l for l, m in t_a_keys if m == a_probe_mod)
            picks = sorted({a_ls[len(a_ls) // 3], a_ls[(2 * len(a_ls)) // 3]}) if len(a_ls) >= 2 else a_ls
            for l in picks:
                a_pairs_to_fetch.append((l, a_probe_mod, t_a_keys[(l, a_probe_mod)][0], v_a_keys[(l, a_probe_mod)][0]))

    same_effective_scales = _configs_match_effective_scales(
        t_src.config,
        v_src.config,
        t_all_inv,
        v_all_inv,
        t_aux_inv,
        v_aux_inv,
        t_src,
        v_src,
        t_r,
        v_r,
        t_alpha,
        v_alpha,
        t_rslora,
        v_rslora,
        t_dora,
        v_dora,
    )

    t_fetch_keys = list(t_b_keys.values()) + [x[2] for x in a_pairs_to_fetch] + [x[0] for x in extra_pairs_to_fetch]
    v_fetch_keys = list(v_b_keys.values()) + [x[3] for x in a_pairs_to_fetch] + [x[1] for x in extra_pairs_to_fetch]

    t_tensors, t_mb = t_src.fetch_tensors(t_fetch_keys)
    v_tensors, v_mb = v_src.fetch_tensors(v_fetch_keys)
    streamed_mb = t_mb + v_mb

    # Non-finite check FIRST on both adapters
    t_nf = [k for k, ten in t_tensors.items() if not bool(torch.isfinite(ten).all().item())]
    v_nf = [k for k, ten in v_tensors.items() if not bool(torch.isfinite(ten).all().item())]
    if t_nf or v_nf:
        return LoraCompareReport(
            target=target,
            vs=vs,
            verdict="NON_FINITE_WEIGHTS",
            target_r=t_r,
            vs_r=v_r,
            target_alpha=t_alpha,
            vs_alpha=v_alpha,
            target_base_model=t_base,
            vs_base_model=v_base,
            shared_modules=selected_mods,
            n_shared_layers_total=len(shared_layers_all),
            n_shared_layers_sampled=len(sampled_layers),
            mean_raw_bbt_cos=None,
            mean_centered_bbt_cos=None,
            late_down_centered_bbt_cos=None,
            mean_max_principal_cos=None,
            a0_direct_cos=None,
            a0_subspace_overlap=None,
            a0_rel_diff=None,
            shared_seed_a0_detected=False,
            exact_weight_clone=False,
            b_direct_cos=None,
            b_rel_diff=None,
            issue_tags=["NON_FINITE_WEIGHTS"],
            notes=[f"Non-finite weights: target={len(t_nf)} tensor(s), vs={len(v_nf)} tensor(s)."],
            target_commit=t_src.resolved_commit,
            vs_commit=v_src.resolved_commit,
            coverage={
                "target_kind": t_src.kind,
                "vs_kind": v_src.kind,
                "warnings": warnings,
                "streamed_mb": round(streamed_mb, 3),
            },
            elapsed_sec=round(time.time() - t0, 2),
        )

    # A_0 seed collision & elementwise/per-row exactness analysis
    a0_direct_vals: list[float] = []
    a0_sub_vals: list[float] = []
    a0_rel_vals: list[float] = []
    a0_hammings: list[int] = []
    dead_a_pairs = 0
    one_sided_dead_a_pairs = 0

    max_abs_diff_all = 0.0
    max_row_rel_all = 0.0
    max_tensor_rel_all = 0.0
    min_direct_cos_all = 1.0
    worst_row_tensor: str | None = None

    def _record_exact_pair(key_lbl: str, T1: torch.Tensor, T2: torch.Tensor) -> tuple[float, float, float, float]:
        nonlocal max_abs_diff_all, max_row_rel_all, max_tensor_rel_all, min_direct_cos_all, worst_row_tensor
        ma, tr, mr, cs = _tensor_diff_metrics(T1, T2)
        if ma > max_abs_diff_all:
            max_abs_diff_all = ma
        if tr > max_tensor_rel_all:
            max_tensor_rel_all = tr
        if mr > max_row_rel_all:
            max_row_rel_all = mr
            worst_row_tensor = key_lbl
        if cs < min_direct_cos_all:
            min_direct_cos_all = cs
        return ma, tr, mr, cs

    for _, _, tak, vak in a_pairs_to_fetch:
        A1 = t_tensors[tak].double()
        A2 = v_tensors[vak].double()
        if A1.shape[1] != A2.shape[1]:
            continue
        if A1.shape == A2.shape:
            _record_exact_pair(tak, A1, A2)
        n1 = float(A1.norm().item())
        n2 = float(A2.norm().item())
        if n1 <= 1e-12 or n2 <= 1e-12:
            dead_a_pairs += 1
            if (n1 <= 1e-12) != (n2 <= 1e-12):
                one_sided_dead_a_pairs += 1
            continue
        if A1.shape == A2.shape:
            a0_direct_vals.append(max(-1.0, min(1.0, float((A1 * A2).sum().item() / (n1 * n2)))))
            a0_rel_vals.append(float((A1 - A2).norm().item() / n2))
            if len(a0_hammings) < 4:
                a0_hammings.append(a0_fingerprint_hamming(_compute_a0_fingerprint(A1), _compute_a0_fingerprint(A2)))
        Q1 = _orthonormal_col_basis(A1.T)
        Q2 = _orthonormal_col_basis(A2.T)
        if Q1.shape[1] > 0 and Q2.shape[1] > 0:
            ov = float((Q1.T @ Q2).pow(2).sum().item() / float(min(Q1.shape[1], Q2.shape[1])))
            a0_sub_vals.append(max(0.0, min(1.0, ov)))
        else:
            a0_sub_vals.append(0.0)

    # Extra shared tensors exactness check (DoRA mag, biases, non_layer, vision, secondary adapter, modules_to_save)
    for tk, vk in extra_pairs_to_fetch:
        _record_exact_pair(tk, t_tensors[tk], v_tensors[vk])

    a0_direct_cos = round(float(np.mean(a0_direct_vals)), 5) if a0_direct_vals else None
    a0_sub_ov = round(float(np.mean(a0_sub_vals)), 5) if a0_sub_vals else None
    a0_rel_diff = round(float(np.mean(a0_rel_vals)), 5) if a0_rel_vals else None
    max_a0_rel_diff = float(np.max(a0_rel_vals)) if a0_rel_vals else None
    min_a0_direct_cos = float(np.min(a0_direct_vals)) if a0_direct_vals else None
    # Empirical cohort separation sits cleanly between 0.05 and 0.30 (0.95 missed ~40% of shared seeds!)
    shared_seed = bool(a0_direct_cos is not None and a0_direct_cos >= 0.30)
    all_a_dead = bool(a_pairs_to_fetch and dead_a_pairs == len(a_pairs_to_fetch))

    # Per-module B B^T subspace comparisons
    mod_records: list[LoraCompareModuleRecord] = []
    all_raw: list[float] = []
    all_cent: list[float] = []
    all_pcos: list[float] = []
    all_b_dcos: list[float] = []
    all_b_rdiff: list[float] = []
    late_down_cent: list[float] = []
    n_dead_pairs = 0
    n_one_sided_dead_b = 0
    n_both_dead_b = 0
    n_total_pairs = 0

    late_cutoff = sampled_layers[len(sampled_layers) // 2] if sampled_layers else 0

    for m in selected_mods:
        m_ls = [l for l in sampled_layers if (l, m) in t_b_keys]
        if not m_ls:
            continue
        m_raw: list[float] = []
        m_cent: list[float] = []
        m_pcos: list[float] = []
        m_dcos: list[float] = []
        m_rdiff: list[float] = []
        tr_m = int(t_tensors[t_b_keys[(m_ls[0], m)]].shape[1])
        vr_m = int(v_tensors[v_b_keys[(m_ls[0], m)]].shape[1])
        out_dim_m = int(t_tensors[t_b_keys[(m_ls[0], m)]].shape[0])

        for l in m_ls:
            n_total_pairs += 1
            B1_t = t_tensors[t_b_keys[(l, m)]]
            B2_t = v_tensors[v_b_keys[(l, m)]]
            if B1_t.shape == B2_t.shape:
                _record_exact_pair(t_b_keys[(l, m)], B1_t, B2_t)
            res = compare_lora_b_subspaces(B1_t, B2_t)
            if res.get("dead_side") is not None:
                n_dead_pairs += 1
                if res["dead_side"] == "both":
                    n_both_dead_b += 1
                else:
                    n_one_sided_dead_b += 1
                continue
            m_raw.append(res["raw_bbt_cos"])
            m_cent.append(res["centered_bbt_cos"])
            m_pcos.append(res["max_principal_cos"])
            if res["b_direct_cos"] is not None:
                m_dcos.append(res["b_direct_cos"])
            if res["b_rel_diff"] is not None:
                m_rdiff.append(res["b_rel_diff"])
            if m == "down_proj" and l >= late_cutoff:
                late_down_cent.append(res["centered_bbt_cos"])

        if m_raw:
            all_raw.extend(m_raw)
            all_cent.extend(m_cent)
            all_pcos.extend(m_pcos)
            all_b_dcos.extend(m_dcos)
            all_b_rdiff.extend(m_rdiff)
            mod_records.append(
                LoraCompareModuleRecord(
                    module=m,
                    n_layers_sampled=len(m_raw),
                    target_r=tr_m,
                    vs_r=vr_m,
                    out_dim=out_dim_m,
                    mean_raw_bbt_cos=round(float(np.mean(m_raw)), 4),
                    mean_centered_bbt_cos=round(float(np.mean(m_cent)), 4),
                    mean_max_principal_cos=round(float(np.mean(m_pcos)), 4),
                    mean_b_direct_cos=round(float(np.mean(m_dcos)), 5) if m_dcos else None,
                    mean_b_rel_diff=round(float(np.mean(m_rdiff)), 5) if m_rdiff else None,
                )
            )

    if not all_raw or n_dead_pairs == n_total_pairs or all_a_dead:
        return LoraCompareReport(
            target=target,
            vs=vs,
            verdict="DEAD_OR_UNTRAINED_LORA",
            target_r=t_r,
            vs_r=v_r,
            target_alpha=t_alpha,
            vs_alpha=v_alpha,
            target_base_model=t_base,
            vs_base_model=v_base,
            shared_modules=selected_mods,
            n_shared_layers_total=len(shared_layers_all),
            n_shared_layers_sampled=len(sampled_layers),
            mean_raw_bbt_cos=round(float(np.mean(all_raw)), 4) if all_raw else 0.0,
            mean_centered_bbt_cos=round(float(np.mean(all_cent)), 4) if all_cent else 0.0,
            late_down_centered_bbt_cos=round(float(np.mean(late_down_cent)), 4) if late_down_cent else None,
            mean_max_principal_cos=round(float(np.mean(all_pcos)), 4) if all_pcos else 0.0,
            a0_direct_cos=a0_direct_cos,
            a0_subspace_overlap=a0_sub_ov,
            a0_rel_diff=a0_rel_diff,
            shared_seed_a0_detected=shared_seed,
            exact_weight_clone=False,
            b_direct_cos=None,
            b_rel_diff=None,
            modules=mod_records,
            issue_tags=["DEAD_OR_UNTRAINED_LORA"],
            notes=["One or both adapters have all-zero lora_B or lora_A weights across sampled layers."],
            target_commit=t_src.resolved_commit,
            vs_commit=v_src.resolved_commit,
            coverage={
                "target_kind": t_src.kind,
                "vs_kind": v_src.kind,
                "b_pairs_checked": len(t_b_keys),
                "a_pairs_checked": len(a_pairs_to_fetch),
                "warnings": warnings,
                "streamed_mb": round(streamed_mb, 3),
            },
            elapsed_sec=round(time.time() - t0, 2),
        )

    mean_raw = round(float(np.mean(all_raw)), 4)
    mean_cent = round(float(np.mean(all_cent)), 4)
    mean_pcos = round(float(np.mean(all_pcos)), 4)
    late_down_c = round(float(np.mean(late_down_cent)), 4) if late_down_cent else None
    b_dcos = round(float(np.mean(all_b_dcos)), 5) if all_b_dcos else None
    b_rdiff = round(float(np.mean(all_b_rdiff)), 5) if all_b_rdiff else None
    max_b_rdiff = float(np.max(all_b_rdiff)) if all_b_rdiff else None
    min_b_dcos = float(np.min(all_b_dcos)) if all_b_dcos else None

    all_tensors_compared = bool(
        same_key_set
        and same_all_shapes
        and set(t_tensors.keys()) == set(t_src.tensor_names)
        and set(v_tensors.keys()) == set(v_src.tensor_names)
    )
    struct_and_scale_match = bool(
        same_key_set
        and same_all_shapes
        and same_effective_scales
        and n_one_sided_dead_b == 0
        and one_sided_dead_a_pairs == 0
        and min_b_dcos is not None
        and max_b_rdiff is not None
    )
    elementwise_exact = bool(struct_and_scale_match and max_abs_diff_all == 0.0)
    # BF16 has 7 mantissa bits (~0.25% RMS / ~0.5% worst-row rounding); 5e-3 tensor & 1e-2 row catches
    # localized single-row edits (e.g. 13-30% Lexotomy) while recognizing true F32<->BF16/F16 recasts.
    near_match_all_rows = bool(
        struct_and_scale_match
        and max_tensor_rel_all <= 5e-3
        and max_row_rel_all <= 1e-2
        and min_direct_cos_all >= 0.999
    )
    localized_edit_detected = bool(
        struct_and_scale_match
        and max_tensor_rel_all <= 5e-3
        and max_row_rel_all > 1e-2
    )

    # EXACT_REUPLOAD_OR_CLONE requires 100% tensors compared, verified matching configs/scales,
    # zero dead layers, and strict elementwise equality (max_abs_diff == 0.0)!
    exact_clone = bool(elementwise_exact and all_tensors_compared and n_dead_pairs == 0 and dead_a_pairs == 0)

    notes: list[str] = []
    if exact_clone:
        verdict = "EXACT_REUPLOAD_OR_CLONE"
        notes.append(
            f"All {len(t_src.tensor_names)} tensors and effective scales are elementwise identical "
            "(max_abs_diff=0.0, max_row_rel_diff=0.0)."
        )
    elif elementwise_exact and all_tensors_compared and (n_both_dead_b > 0 or dead_a_pairs > 0):
        verdict = "PARTIAL_DEAD_EXACT_CLONE"
        exact_clone = True
        notes.append(
            f"All {len(t_src.tensor_names)} tensors and effective scales are elementwise identical, "
            f"sharing {n_both_dead_b} zero B pair(s) and {dead_a_pairs} zero A pair(s)."
        )
    elif localized_edit_detected:
        verdict = "LOCALIZED_WEIGHT_EDIT"
        notes.append(
            f"Whole-tensor relative diff is small ({max_tensor_rel_all:.6f}), but a localized row-level edit "
            f"was detected (max_row_rel_diff={max_row_rel_all:.4f} in {worst_row_tensor})."
        )
    elif near_match_all_rows and all_tensors_compared:
        verdict = "NEAR_EXACT_RECAST_OR_CLONE"
        notes.append(
            f"All {len(t_src.tensor_names)} tensors match within precision-recast bounds "
            f"(max_abs_diff={max_abs_diff_all:.3e}, max_tensor_rel_diff={max_tensor_rel_all:.6f}, "
            f"max_row_rel_diff={max_row_rel_all:.6f})."
        )
    elif near_match_all_rows:
        if n_both_dead_b > 0 or dead_a_pairs > 0:
            verdict = "PARTIAL_DEAD_MATCH_IN_SAMPLE"
        else:
            verdict = "MATCHES_IN_SAMPLE"
        notes.append(
            f"All sampled tensors ({len(t_tensors)}/{len(t_src.tensor_names)}) and header shapes/scales matched "
            f"(max_abs_diff={max_abs_diff_all:.3e}, max_row_rel_diff={max_row_rel_all:.6f}), "
            "but unsampled tensors were not read; re-run with --all-modules for whole-adapter exact clone verification."
        )
    elif mean_cent >= 0.35 or (late_down_c is not None and late_down_c >= 0.45 and mean_cent >= 0.25):
        verdict = "FUNCTIONAL_OUTPUT_TWINS"
        if shared_seed:
            notes.append(
                f"High learned output-subspace alignment (centered B B^T cos={mean_cent:.3f}) "
                f"and shared A_0 seed (cos(A)={a0_direct_cos:.4f})."
            )
        elif a0_direct_cos is not None:
            notes.append(
                f"Independent-seed functional twins: high learned output-subspace alignment "
                f"(centered B B^T cos={mean_cent:.3f}, cos(A)={a0_direct_cos:.4f})."
            )
        else:
            notes.append(
                f"Cross-rank functional twins: high learned output-subspace alignment "
                f"(centered B B^T cos={mean_cent:.3f})."
            )
        if not (t_src.has_config and v_src.has_config):
            notes.append("One or both adapters lacked adapter_config.json; effective scaling could not be verified.")
        elif not same_effective_scales:
            notes.append("Effective scaling (lora_alpha / r / rsLoRA / DoRA / patterns) differs between adapters.")
    elif shared_seed and mean_cent < 0.15:
        verdict = "SHARED_SEED_A0_COLLISION"
        notes.append(
            f"Shared PEFT PRNG initialization fossil detected (cos(A)={a0_direct_cos:.4f}), "
            f"but learned output subspaces are unrelated (centered B B^T cos={mean_cent:.3f}). "
            "Naive raw Delta-W similarity would be confounded by A_0."
        )
    elif mean_cent >= 0.15:
        verdict = "PARTIAL_SUBSPACE_OVERLAP"
        notes.append(
            f"Moderate learned output-subspace overlap (centered B B^T cos={mean_cent:.3f}, "
            f"max principal cos={mean_pcos:.3f}), consistent with shared domain or partial task overlap."
        )
    else:
        verdict = "DISTINCT_ADAPTERS"

    cmp_issues: list[str] = []
    if n_dead_pairs > 0 or dead_a_pairs > 0:
        cmp_issues.append("PARTIAL_DEAD_LAYERS")
        warnings.append(
            f"{n_dead_pairs}/{n_total_pairs} sampled B pairs ({n_one_sided_dead_b} one-sided, {n_both_dead_b} both-zero) "
            f"and {dead_a_pairs}/{len(a_pairs_to_fetch)} sampled A pairs had zero weights."
        )

    return LoraCompareReport(
        target=target,
        vs=vs,
        verdict=verdict,
        target_r=t_r,
        vs_r=v_r,
        target_alpha=t_alpha,
        vs_alpha=v_alpha,
        target_base_model=t_base,
        vs_base_model=v_base,
        shared_modules=selected_mods,
        n_shared_layers_total=len(shared_layers_all),
        n_shared_layers_sampled=len(sampled_layers),
        mean_raw_bbt_cos=mean_raw,
        mean_centered_bbt_cos=mean_cent,
        late_down_centered_bbt_cos=late_down_c,
        mean_max_principal_cos=mean_pcos,
        a0_direct_cos=a0_direct_cos,
        a0_subspace_overlap=a0_sub_ov,
        a0_rel_diff=a0_rel_diff,
        shared_seed_a0_detected=shared_seed,
        exact_weight_clone=exact_clone,
        b_direct_cos=b_dcos,
        b_rel_diff=b_rdiff,
        modules=mod_records,
        issue_tags=cmp_issues,
        notes=notes,
        target_commit=t_src.resolved_commit,
        vs_commit=v_src.resolved_commit,
        coverage={
            "target_kind": t_src.kind,
            "vs_kind": v_src.kind,
            "target_adapter_name": t_adp,
            "vs_adapter_name": v_adp,
            "modules_compared": selected_mods,
            "b_pairs_checked": len(t_b_keys),
            "a_pairs_checked": len(a_pairs_to_fetch),
            "extra_pairs_checked": len(extra_pairs_to_fetch),
            "tensors_compared": len(t_tensors),
            "target_tensors_total": len(t_src.tensor_names),
            "vs_tensors_total": len(v_src.tensor_names),
            "all_tensors_compared": all_tensors_compared,
            "same_key_set": same_key_set,
            "same_all_shapes": same_all_shapes,
            "same_effective_scales": same_effective_scales,
            "max_abs_diff": max_abs_diff_all,
            "max_tensor_rel_diff": round(max_tensor_rel_all, 6),
            "max_row_rel_diff": round(max_row_rel_all, 6),
            "worst_row_tensor": worst_row_tensor,
            "max_b_rel_diff": round(max_b_rdiff, 6) if max_b_rdiff is not None else None,
            "min_b_direct_cos": round(min_b_dcos, 6) if min_b_dcos is not None else None,
            "max_a0_rel_diff": round(max_a0_rel_diff, 6) if max_a0_rel_diff is not None else None,
            "a0_simhash_hamming_bits": int(round(float(np.mean(a0_hammings)))) if a0_hammings else None,
            "layers_sampled_indices": sampled_layers,
            "warnings": warnings,
            "streamed_mb": round(streamed_mb, 3),
        },
        elapsed_sec=round(time.time() - t0, 2),
    )
