"""Weight MRI v0.8.0 — The Adam Embedding Ledger (``census-hf``).

Recovers an exact or decay-corrected token-level training-exposure census directly from
untied, unfrozen input embedding weights (``model.embed_tokens.weight``) without running
inference or downloading full checkpoints:

- In standard full-weight fine-tuning with untied embeddings, ``nn.Embedding`` backward
  scatters exact ``0.0`` gradient to tokens absent from ``input_ids`` (or appearing only
  after the last loss-bearing token under causal masking).
- Absent rows remain identical to the parent (cast to the target's storage dtype when
  ``g == 1``) or follow a single global scalar AdamW weight-decay factor
  ``g = prod_t (1 - eta_t * lambda)`` recovered in a chunked pass (plus a compact
  moved-row statistics pass when ``g != 1``) via IEEE round-to-nearest-even ULP
  interval intersection.
- Under Adam, low-occurrence tokens exhibit flat bimodal coordinate displacements
  (low kurtosis ``< 1.2``) whose vernier-band magnitude gives an order-of-magnitude
  learning-rate range ``[q / 31.8, q / 5.2]``.

Validated at 100% recall and 0 false positives on real lab runs (``simplescaling/s1.1-7B``
and ``allenai/Llama-3.1-Tulu-3-8B-SFT`` across 748M tokens), with explicit guards against
tied embeddings, frozen embeddings, low-rank abliteration edits, parent mismatches, and
missing unmoved floors.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import math
import sys
import threading
import time
from typing import Any

import numpy as np

from .archaeology import _ArchSource
from .autopsy import load_vocab_lookup
from .lora import _decode_vocab_token, _is_readable_vocab_token, _resolve_vocab_token
from .remote import decode_safetensors_tensor


_SUPPORTED_FLOAT_DTYPES = frozenset({"BF16", "F16", "F32", "F64"})
_DTYPE_PRECISION_RANK: dict[str, int] = {"BF16": 0, "F16": 1, "F32": 2, "F64": 3}
_BF16_DECAY_VISIBILITY_FLOOR = 2.0 ** -9  # ~0.001953; smaller decay rounds away in BF16


# ---------------------------------------------------------------------------
# Report dataclasses
# ---------------------------------------------------------------------------

@dataclass
class CensusTokenRecord:
    token_id: int
    token: str
    disp_norm: float
    disp_ratio_vs_local_med: float | None = None
    kurtosis: float | None = None
    vernier_med_abs: float | None = None
    n_changed_coords: int | None = None
    status: str = "MOVED"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CensusReport:
    target: str
    parent: str
    verdict: str
    embed_key: str
    target_dtype: str | None
    parent_dtype: str | None
    vocab_compared: int
    hidden_dim: int
    tie_evidence: str | None
    g_lo: float | None
    g_hi: float | None
    g_mid: float | None
    g_support_rows: int
    decay_integral_lo: float | None
    decay_integral_hi: float | None
    decay_visibility_floor: float
    n_moved: int
    n_unmoved: int
    n_unmoved_live: int
    n_junk_norm: int
    n_ambiguous: int
    median_row_cos: float | None
    delta_top1_energy: float | None
    lr_range: list[float] | None
    vernier_quantum_median: float | None
    n_low_occurrence_candidates: int
    delta_top4_energy: float | None = None
    low_occurrence_candidates: list[CensusTokenRecord] = field(default_factory=list)
    top_disproportionate: list[CensusTokenRecord] = field(default_factory=list)
    unmoved_sample: list[dict[str, Any]] = field(default_factory=list)
    probe_tokens: list[dict[str, Any]] = field(default_factory=list)
    issue_tags: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    target_commit: str | None = None
    parent_commit: str | None = None
    elapsed_sec: float = 0.0
    streamed_mb: float = 0.0
    peak_rss_mb: float = 0.0
    coverage: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["low_occurrence_candidates"] = [x.to_dict() for x in self.low_occurrence_candidates]
        d["top_disproportionate"] = [x.to_dict() for x in self.top_disproportionate]
        return d


# ---------------------------------------------------------------------------
# Low-level BF16 / F16 / F32 / F64 interval arithmetic helpers
# ---------------------------------------------------------------------------

def _bf16_u16_to_f32(u: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(u, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def _f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Round float32 array to nearest-even BF16 stored as uint16."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    u = arr.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return ((u + rounding_bias) >> np.uint32(16)).astype(np.uint16)


def _cast_to_storage_dtype(arr: np.ndarray, dtype_name: str) -> np.ndarray:
    """Round an array to the value grid of ``dtype_name`` (returning float64 if F64, else float32)."""
    if dtype_name == "BF16":
        return _bf16_u16_to_f32(_f32_to_bf16_u16(arr.astype(np.float32, copy=False)))
    if dtype_name == "F16":
        return arr.astype(np.float16).astype(np.float32)
    if dtype_name == "F32":
        return arr.astype(np.float32, copy=False)
    if dtype_name == "F64":
        return arr.astype(np.float64, copy=False)
    return arr.astype(np.float32, copy=False)


def _decode_raw_rows(raw: bytes, dtype_name: str, shape: list[int]) -> tuple[np.ndarray, np.ndarray | None]:
    """Decode raw safetensors bytes into (float_array, optional_bf16_u16_array).

    Returns float64 for ``F64`` tensors so double precision is preserved, and float32
    (plus native uint16 for ``BF16``) otherwise.
    """
    if dtype_name == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
        return _bf16_u16_to_f32(u16), u16
    if dtype_name == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy(), None
    if dtype_name == "F16":
        return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32), None
    if dtype_name == "F64":
        return np.frombuffer(raw, dtype="<f8").reshape(shape).copy(), None
    ten = decode_safetensors_tensor(raw, dtype_name, shape)
    return ten.float().numpy(), None


def _row_bf16_interval_bounds(
    au: np.ndarray,
    b_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact per-row BF16 scalar-decay brackets ``(lo0, hi0, lo1, hi1)``.

    Respects IEEE-754 round-to-nearest-even tie semantics: even mantissas ``(m & 1) == 0``
    include exact midpoint ties (nudged outward by ``1e-12``), while odd mantissas remain
    strictly open — fixing round-number decay factors (e.g. ``0.95, 0.97, 0.98, 0.99``)
    without allowing false closed-endpoint ties.
    """
    m = (au & np.uint16(0x7FFF)).astype(np.int32)
    even_m = (m & 1) == 0
    ab = np.abs(b_arr).astype(np.float64)
    a_neg = (au >> np.uint16(15)).astype(np.bool_)
    b_neg = np.signbit(b_arr)
    same_sign = (a_neg == b_neg) | (m == 0)

    def _mag_step(k: int) -> np.ndarray:
        stepped = np.clip(m + k, 0, 0x7F7F).astype(np.uint16)
        return _bf16_u16_to_f32(stepped).astype(np.float64)

    a0 = _mag_step(0)
    ap1 = _mag_step(1)
    am1 = _mag_step(-1)
    ap2 = _mag_step(2)
    am2 = _mag_step(-2)

    z = ab == 0.0
    denom = np.where(z, 1.0, ab)

    eps = 1e-12
    lo0_raw = np.where(m == 0, 0.0, 0.5 * (a0 + am1) / denom)
    hi0_raw = 0.5 * (a0 + ap1) / denom
    # Even mantissas include midpoint ties (closed, nudged outward by eps);
    # odd mantissas exclude midpoint ties (strictly open, nudged inward by 2*eps)
    # so adjacent cells at power-of-two / max-mantissa boundaries never falsely overlap.
    lo0_raw = np.where(even_m & (m > 0), lo0_raw * (1.0 - eps), lo0_raw * (1.0 + 2.0 * eps))
    hi0_raw = np.where(even_m, hi0_raw * (1.0 + eps), hi0_raw * (1.0 - 2.0 * eps))

    lo1_raw = np.where(m <= 1, 0.0, 0.5 * (am1 + am2) / denom)
    hi1_raw = 0.5 * (ap1 + ap2) / denom
    # 1-ULP widened cell boundary corresponds to m+-1 (opposite parity of m)
    odd_m = ~even_m
    lo1_raw = np.where(odd_m & (m > 1), lo1_raw * (1.0 - eps), lo1_raw)
    hi1_raw = np.where(odd_m, hi1_raw * (1.0 + eps), hi1_raw)

    lo0 = np.where(z, -9.0, lo0_raw)
    hi0 = np.where(z, 9.0, hi0_raw)
    lo1 = np.where(z, -9.0, lo1_raw)
    hi1 = np.where(z, 9.0, hi1_raw)

    bad = ((~same_sign) | (z & (m > 0))).any(axis=1)
    r_lo0 = np.where(bad, 9.0, lo0.max(axis=1))
    r_hi0 = np.where(bad, -9.0, hi0.min(axis=1))
    r_lo1 = np.where(bad, 9.0, lo1.max(axis=1))
    r_hi1 = np.where(bad, -9.0, hi1.min(axis=1))
    return r_lo0, r_hi0, r_lo1, r_hi1


def _row_fp_interval_bounds(
    a_arr: np.ndarray,
    b_arr: np.ndarray,
    *,
    fp_dtype: Any,
    slack_ulps: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Native F16/F32/F64 ULP interval brackets with IEEE tie-to-even parity and multi-step slack."""
    a_cast = np.ascontiguousarray(a_arr, dtype=fp_dtype)
    aa = np.abs(a_cast).astype(np.float64)
    ab = np.abs(b_arr).astype(np.float64)
    same_sign = (np.signbit(a_cast) == np.signbit(b_arr)) | (aa == 0.0)

    # Determine mantissa LSB parity for exact tie-to-even handling
    if fp_dtype is np.float16:
        even_m = (a_cast.view(np.uint16) & np.uint16(1)) == 0
    elif fp_dtype is np.float32:
        even_m = (a_cast.view(np.uint32) & np.uint32(1)) == 0
    else:
        even_m = (a_cast.view(np.uint64) & np.uint64(1)) == 0

    a_abs = np.abs(a_cast)
    pos_inf = fp_dtype(np.inf)
    zero_n = fp_dtype(0.0)
    ap1 = np.nextafter(a_abs, pos_inf).astype(np.float64)
    am1 = np.nextafter(a_abs, zero_n).astype(np.float64)

    # Multi-step slack (1 ULP for F16; e.g. 16 ULPs for F32 / 64 ULPs for F64 to absorb multi-step AdamW drift)
    ulp_up = ap1 - aa
    ulp_dn = aa - am1
    ap_slack = aa + (float(slack_ulps) + 0.5) * ulp_up
    am_slack = np.maximum(0.0, aa - (float(slack_ulps) + 0.5) * ulp_dn)

    z = ab == 0.0
    denom = np.where(z, 1.0, ab)
    eps = 1e-12 if fp_dtype is not np.float64 else 1e-15

    lo0_raw = np.where(aa == 0.0, 0.0, 0.5 * (aa + am1) / denom)
    hi0_raw = 0.5 * (aa + ap1) / denom
    in_eps = 0.0 if fp_dtype is np.float64 else 2.0 * eps
    lo0_raw = np.where(even_m & (aa > 0.0), lo0_raw * (1.0 - eps), lo0_raw * (1.0 + in_eps))
    hi0_raw = np.where(even_m, hi0_raw * (1.0 + eps), hi0_raw * (1.0 - in_eps))

    lo1_raw = np.where(am_slack <= 0.0, 0.0, am_slack / denom) * (1.0 - eps)
    hi1_raw = (ap_slack / denom) * (1.0 + eps)

    lo0 = np.where(z, -9.0, lo0_raw)
    hi0 = np.where(z, 9.0, hi0_raw)
    lo1 = np.where(z, -9.0, lo1_raw)
    hi1 = np.where(z, 9.0, hi1_raw)

    bad = ((~same_sign) | (z & (aa > 0.0))).any(axis=1)
    r_lo0 = np.where(bad, 9.0, lo0.max(axis=1))
    r_hi0 = np.where(bad, -9.0, hi0.min(axis=1))
    r_lo1 = np.where(bad, 9.0, lo1.max(axis=1))
    r_hi1 = np.where(bad, -9.0, hi1.min(axis=1))
    return r_lo0, r_hi0, r_lo1, r_hi1


def _open_interval_mode(lo: np.ndarray, hi: np.ndarray) -> tuple[float, float, int]:
    """Find the most-overlapped strictly open interval ``(g_lo, g_hi)``.

    Processes closing endpoints (``-1``) strictly BEFORE opening endpoints (``+1``) on
    ties via ``np.lexsort((weights, coords))`` so touching endpoints never form a false
    zero-width overlap.
    """
    valid = np.isfinite(lo) & np.isfinite(hi) & (lo < hi)
    lo_v = lo[valid]
    hi_v = hi[valid]
    n = int(lo_v.size)
    if n == 0:
        return 1.0, 1.0, 0
    coords = np.concatenate([lo_v, hi_v])
    weights = np.concatenate([np.ones(n, dtype=np.int32), -np.ones(n, dtype=np.int32)])
    order = np.lexsort((weights, coords))
    cs = np.cumsum(weights[order])
    k = int(np.argmax(cs))
    sup = int(cs[k])
    if sup <= 0 or k + 1 >= len(order):
        return 1.0, 1.0, 0
    gl = float(coords[order[k]])
    gh = float(coords[order[k + 1]])
    if not (gl < gh):
        return 1.0, 1.0, 0
    return gl, gh, sup


def _distinct_mantissa_count(b_arr: np.ndarray) -> np.ndarray:
    """Count distinct BF16-level mantissa bytes on strided columns to filter constant junk rows."""
    stride = max(1, b_arr.shape[1] // 256)
    sub = np.ascontiguousarray(b_arr[:, ::stride], dtype=np.float32)
    mant = (sub.view(np.uint32) >> np.uint32(16)) & np.uint32(0x7F)
    out = np.empty(b_arr.shape[0], dtype=np.int32)
    for i in range(b_arr.shape[0]):
        out[i] = int(np.unique(mant[i]).size)
    return out


def _peak_rss_mb() -> float:
    try:
        import resource  # POSIX only; lazy import keeps package importable on Windows
    except ImportError:
        return 0.0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(rss / (1024.0 * 1024.0), 1)
    return round(rss / 1024.0, 1)


def _rolling_local_median(values: np.ndarray, valid_mask: np.ndarray, window: int = 512) -> np.ndarray:
    """Estimate local median displacement as a function of token-ID rank in O(V)."""
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out
    half = max(32, window // 2)
    step = max(16, window // 8)
    centers = list(range(0, n, step))
    if centers[-1] != n - 1:
        centers.append(n - 1)
    c_vals = np.full(len(centers), np.nan, dtype=np.float64)
    for idx, c in enumerate(centers):
        lo = max(0, c - half)
        hi = min(n, c + half)
        m = valid_mask[lo:hi]
        if int(m.sum()) >= 5:
            c_vals[idx] = float(np.median(values[lo:hi][m]))
    finite = np.isfinite(c_vals)
    if not finite.any():
        return out
    cx = np.asarray(centers, dtype=np.float64)[finite]
    cy = c_vals[finite]
    out[:] = np.interp(np.arange(n, dtype=np.float64), cx, cy)
    return out


def _empty_report(
    *,
    target: str,
    parent: str,
    verdict: str,
    embed_key: str,
    target_dtype: str | None,
    parent_dtype: str | None,
    vocab_compared: int = 0,
    hidden_dim: int = 0,
    tie_evidence: str | None = None,
    n_junk_norm: int = 0,
    median_row_cos: float | None = None,
    issue_tags: list[str] | None = None,
    notes: list[str] | None = None,
    target_commit: str | None = None,
    parent_commit: str | None = None,
    t0: float = 0.0,
    streamed_mb: float = 0.0,
    coverage: dict[str, Any] | None = None,
) -> CensusReport:
    return CensusReport(
        target=target,
        parent=parent,
        verdict=verdict,
        embed_key=embed_key,
        target_dtype=target_dtype,
        parent_dtype=parent_dtype,
        vocab_compared=vocab_compared,
        hidden_dim=hidden_dim,
        tie_evidence=tie_evidence,
        g_lo=None,
        g_hi=None,
        g_mid=None,
        g_support_rows=0,
        decay_integral_lo=None,
        decay_integral_hi=None,
        decay_visibility_floor=_BF16_DECAY_VISIBILITY_FLOOR,
        n_moved=0,
        n_unmoved=0,
        n_unmoved_live=0,
        n_junk_norm=n_junk_norm,
        n_ambiguous=0,
        median_row_cos=median_row_cos,
        delta_top1_energy=None,
        delta_top4_energy=None,
        lr_range=None,
        vernier_quantum_median=None,
        n_low_occurrence_candidates=0,
        issue_tags=list(issue_tags or []),
        notes=list(notes or []),
        target_commit=target_commit,
        parent_commit=parent_commit,
        elapsed_sec=round(time.time() - t0, 2) if t0 > 0 else 0.0,
        streamed_mb=round(streamed_mb, 3),
        peak_rss_mb=_peak_rss_mb(),
        coverage=dict(coverage or {}),
    )


# ---------------------------------------------------------------------------
# Pure array census analyzer (testable offline without network I/O)
# ---------------------------------------------------------------------------

def analyze_embedding_census_arrays(
    target_arr: np.ndarray,
    parent_arr: np.ndarray,
    *,
    target_name: str = "target",
    parent_name: str = "parent",
    embed_key: str = "model.embed_tokens.weight",
    target_dtype: str = "BF16",
    parent_dtype: str = "BF16",
    target_bf16_u16: np.ndarray | None = None,
    tie_evidence: str | None = None,
    id_to_tok: dict[int, str] | None = None,
    probe_specs: list[tuple[str, int | None]] | None = None,
    top_k: int = 25,
    min_unmoved_live: int = 64,
    chunk_rows: int = 1024,
) -> CensusReport:
    """Run the Adam Embedding Ledger on in-memory float arrays."""
    t0 = time.time()
    if (
        target_arr.ndim != 2
        or parent_arr.ndim != 2
        or target_arr.shape[1] != parent_arr.shape[1]
        or target_arr.shape[0] <= 0
        or parent_arr.shape[0] <= 0
        or target_arr.shape[1] <= 0
    ):
        return _empty_report(
            target=target_name,
            parent=parent_name,
            verdict="SHAPE_MISMATCH",
            embed_key=embed_key,
            target_dtype=target_dtype,
            parent_dtype=parent_dtype,
            tie_evidence=tie_evidence,
            issue_tags=[f"SHAPE_MISMATCH({list(target_arr.shape)} vs {list(parent_arr.shape)})"],
            t0=t0,
        )

    V = min(int(target_arr.shape[0]), int(parent_arr.shape[0]))
    H = int(target_arr.shape[1])

    if tie_evidence is not None:
        return _empty_report(
            target=target_name,
            parent=parent_name,
            verdict="NOT_APPLICABLE_TIED",
            embed_key=embed_key,
            target_dtype=target_dtype,
            parent_dtype=parent_dtype,
            vocab_compared=V,
            hidden_dim=H,
            tie_evidence=tie_evidence,
            notes=[
                f"Embeddings are tied ({tie_evidence}); softmax output gradients touch every row so exact seen/unseen census does not apply."
            ],
            t0=t0,
        )

    def _chunk_provider(s: int, e: int) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, float]:
        a_sl = target_arr[s:e]
        b_sl = parent_arr[s:e]
        au_sl = target_bf16_u16[s:e] if target_bf16_u16 is not None else None
        return a_sl, au_sl, b_sl, 0.0

    return _run_census_engine(
        V=V,
        H=H,
        chunk_provider=_chunk_provider,
        target_name=target_name,
        parent_name=parent_name,
        embed_key=embed_key,
        target_dtype=target_dtype,
        parent_dtype=parent_dtype,
        tie_evidence=None,
        id_to_tok=id_to_tok or {},
        probe_specs=probe_specs or [],
        top_k=top_k,
        min_unmoved_live=min_unmoved_live,
        chunk_rows=chunk_rows,
        workers=1,
        t0=t0,
    )


def _run_census_engine(
    *,
    V: int,
    H: int,
    chunk_provider: Any,
    target_name: str,
    parent_name: str,
    embed_key: str,
    target_dtype: str,
    parent_dtype: str,
    tie_evidence: str | None,
    id_to_tok: dict[int, str],
    probe_specs: list[tuple[str, int | None]],
    top_k: int,
    min_unmoved_live: int,
    chunk_rows: int,
    workers: int,
    t0: float,
) -> CensusReport:
    """Chunked open-interval census engine with moved-row low-rank guard."""
    # Interval rounding grid is determined by the TARGET storage dtype (the final quantized storage format)
    use_bf16_grid = target_dtype == "BF16"
    if target_dtype == "F16":
        fp_grid_dtype: Any = np.float16
        fp_slack_ulps = 1
    elif target_dtype == "F64":
        fp_grid_dtype = np.float64
        fp_slack_ulps = 512
    else:
        fp_grid_dtype = np.float32
        fp_slack_ulps = 256  # absorbs multi-step F32 AdamW float rounding (~3e-5 rel vs ~1e-4+ Adam step)

    eq = np.zeros(V, dtype=np.bool_)
    n_changed_raw = np.zeros(V, dtype=np.int32)
    bn = np.zeros(V, dtype=np.float64)
    rcos = np.full(V, np.nan, dtype=np.float64)
    dist = np.zeros(V, dtype=np.int32)
    lo0 = np.full(V, 9.0, dtype=np.float64)
    hi0 = np.full(V, -9.0, dtype=np.float64)
    lo1 = np.full(V, 9.0, dtype=np.float64)
    hi1 = np.full(V, -9.0, dtype=np.float64)
    dnorm_g1 = np.zeros(V, dtype=np.float64)
    kurt_g1 = np.full(V, np.nan, dtype=np.float64)
    vern_g1 = np.full(V, np.nan, dtype=np.float64)

    # Reservoir of non-equal live rows for Guard 4 (low-rank SVD sampled directly from MOVED rows!)
    svd_cap = 1500
    svd_lock = threading.Lock()
    svd_rows: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    svd_seen = 0
    svd_rng = np.random.default_rng(20260800)

    non_finite_found = False

    def _process_chunk(s: int) -> float:
        nonlocal non_finite_found, svd_seen
        e = min(V, s + chunk_rows)
        a_arr, a_u16, b_arr, mb = chunk_provider(s, e)
        if not (np.isfinite(a_arr).all() and np.isfinite(b_arr).all()):
            non_finite_found = True
            return mb

        a64 = a_arr.astype(np.float64, copy=False)
        b64 = b_arr.astype(np.float64, copy=False)
        an = np.linalg.norm(a64, axis=1)
        b_norm = np.linalg.norm(b64, axis=1)
        bn[s:e] = b_norm
        valid_n = (an > 1e-12) & (b_norm > 1e-12)
        if valid_n.any():
            rcos_chunk = np.full(e - s, np.nan, dtype=np.float64)
            rcos_chunk[valid_n] = (a64[valid_n] * b64[valid_n]).sum(axis=1) / (an[valid_n] * b_norm[valid_n])
            rcos[s:e] = rcos_chunk
        d_chunk = _distinct_mantissa_count(b_arr)
        dist[s:e] = d_chunk

        # Cast parent to target storage dtype before g==1 equality comparison so lossless/lossy
        # cross-dtype storage casts (BF16<-F32, F16<-BF16, BF16<-F16) never produce false MOVED rows!
        # Plain `==` treats +0.0 == -0.0 cleanly (avoiding false signed-zero moves).
        b_cast = _cast_to_storage_dtype(b_arr, target_dtype)
        a_cmp = _cast_to_storage_dtype(a_arr, target_dtype)
        same_coord = a_cmp == b_cast
        row_eq = same_coord.all(axis=1)
        eq[s:e] = row_eq
        n_changed_raw[s:e] = (~same_coord).sum(axis=1).astype(np.int32)

        live_chunk = (b_norm > 1e-3) & (d_chunk >= 16)
        neq_local = np.where(~row_eq)[0]
        if neq_local.size > 0:
            # Sample non-equal live rows into bounded reservoir for low-rank SVD check
            neq_live_local = neq_local[live_chunk[neq_local]]
            if neq_live_local.size > 0:
                with svd_lock:
                    for loc_i in neq_live_local:
                        gid = int(s + loc_i)
                        svd_seen += 1
                        if len(svd_rows) < svd_cap:
                            svd_rows[gid] = (a_arr[loc_i].astype(np.float32, copy=True), b_arr[loc_i].astype(np.float32, copy=True))
                        else:
                            j_rep = int(svd_rng.integers(0, svd_seen))
                            if j_rep < svd_cap:
                                # Deterministic replacement of an existing reservoir slot
                                old_key = next(iter(svd_rows)) if j_rep == 0 else list(svd_rows.keys())[j_rep]
                                del svd_rows[old_key]
                                svd_rows[gid] = (a_arr[loc_i].astype(np.float32, copy=True), b_arr[loc_i].astype(np.float32, copy=True))

            for off in range(0, neq_local.size, 256):
                sub_ix = neq_local[off : off + 256]
                a_sub = a_arr[sub_ix]
                b_sub = b_arr[sub_ix]
                if use_bf16_grid:
                    au_sub = a_u16[sub_ix] if a_u16 is not None else _f32_to_bf16_u16(a_sub.astype(np.float32, copy=False))
                    r_lo0, r_hi0, r_lo1, r_hi1 = _row_bf16_interval_bounds(au_sub, b_sub)
                else:
                    r_lo0, r_hi0, r_lo1, r_hi1 = _row_fp_interval_bounds(
                        a_sub, b_sub, fp_dtype=fp_grid_dtype, slack_ulps=fp_slack_ulps
                    )
                g_ix = s + sub_ix
                lo0[g_ix] = r_lo0
                hi0[g_ix] = r_hi0
                lo1[g_ix] = r_lo1
                hi1[g_ix] = r_hi1

                dl = a_sub.astype(np.float64) - b_sub.astype(np.float64)
                dnorm_g1[g_ix] = np.linalg.norm(dl, axis=1)
                m2 = np.mean(dl * dl, axis=1)
                m4 = np.mean((dl * dl) ** 2, axis=1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    kurt_g1[g_ix] = np.where(m2 > 1e-30, m4 / (m2 * m2), np.nan)

                ab_sub = np.abs(b_sub)
                fine_mask = (ab_sub >= (2.0 ** -10)) & (ab_sub < (2.0 ** -8))
                for k_loc, g_row in enumerate(g_ix):
                    fm = fine_mask[k_loc]
                    if int(fm.sum()) >= 16:
                        nz = np.abs(dl[k_loc][fm])
                        nz = nz[nz > 0.0]
                        if nz.size >= 16:
                            vern_g1[g_row] = float(np.median(nz))
        # Also compute ULP scalar-decay brackets for bit-equal non-zero rows so tiny g != 1
        # (e.g. short BF16<-F32 AdamW runs or 1e-37 junk rows) include equal rows in the g vote
        # and never misclassify equal unseen rows as MOVED!
        eq_local = np.where(row_eq & (b_norm > 0.0))[0]
        for off in range(0, eq_local.size, 256):
            sub_ix = eq_local[off : off + 256]
            a_sub = a_arr[sub_ix]
            b_sub = b_arr[sub_ix]
            if use_bf16_grid:
                au_sub = a_u16[sub_ix] if a_u16 is not None else _f32_to_bf16_u16(a_sub.astype(np.float32, copy=False))
                r_eq = _row_bf16_interval_bounds(au_sub, b_sub)
            else:
                r_eq = _row_fp_interval_bounds(a_sub, b_sub, fp_dtype=fp_grid_dtype, slack_ulps=fp_slack_ulps)
            g_ix = s + sub_ix
            lo0[g_ix], hi0[g_ix], lo1[g_ix], hi1[g_ix] = r_eq
        return mb

    starts = list(range(0, V, chunk_rows))
    if workers > 1 and len(starts) > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            total_mb = float(sum(ex.map(_process_chunk, starts)))
    else:
        total_mb = float(sum(_process_chunk(s) for s in starts))

    if non_finite_found:
        return _empty_report(
            target=target_name,
            parent=parent_name,
            verdict="NON_FINITE_WEIGHTS",
            embed_key=embed_key,
            target_dtype=target_dtype,
            parent_dtype=parent_dtype,
            vocab_compared=V,
            hidden_dim=H,
            tie_evidence=tie_evidence,
            issue_tags=["NON_FINITE_WEIGHTS"],
            t0=t0,
            streamed_mb=total_mb,
        )

    # Require at least min(16, max(4, H // 4)) distinct mantissas on narrow test fixtures, and 16 on real H >= 64
    min_dist = 16 if H >= 64 else max(2, H // 4)
    live = (bn > 1e-3) & (dist >= min_dist)
    n_junk = int((~live).sum())
    live_cos = rcos[live & np.isfinite(rcos)]
    med_cos = round(float(np.median(live_cos)), 6) if live_cos.size > 0 else None

    # Guard 5: Wrong parent check (median row cosine < 0.90)
    if med_cos is None or med_cos < 0.90:
        return _empty_report(
            target=target_name,
            parent=parent_name,
            verdict="PARENT_MISMATCH",
            embed_key=embed_key,
            target_dtype=target_dtype,
            parent_dtype=parent_dtype,
            vocab_compared=V,
            hidden_dim=H,
            tie_evidence=tie_evidence,
            n_junk_norm=n_junk,
            median_row_cos=med_cos,
            issue_tags=[f"PARENT_MISMATCH(median_row_cos={med_cos})"],
            notes=[
                "Median live embedding row cosine is below 0.90; target and parent do not share the same base embedding initialization."
            ],
            t0=t0,
            streamed_mb=total_mb,
        )

    # Fit global decay/scaling interval via strictly open-interval sweep over ALL live non-zero rows
    # (including bit-equal rows so partial-flip tiny-decay runs vote consistently on g).
    eq_live_count = int((eq & live).sum())
    c0 = (lo0 < hi0) & live
    if int(c0.sum()) >= 8:
        gl, gh, sup = _open_interval_mode(lo0[c0], hi0[c0])
    else:
        gl, gh, sup = 1.0, 1.0, 0

    if sup < 8:
        c1 = (lo1 < hi1) & live
        if int(c1.sum()) >= 8:
            gl1, gh1, sup1 = _open_interval_mode(lo1[c1], hi1[c1])
            if sup1 > sup:
                gl, gh, sup = gl1, gh1, sup1

    # Prefer g == 1 when bit-equal live rows beat the scaled mode OR 1.0 lies strictly inside (gl, gh) with bit-equal support
    if eq_live_count >= sup or (gl < 1.0 < gh and eq_live_count >= 8) or sup < 8:
        is_scaled = False
        gl, gh = 1.0, 1.0
        g_mid = 1.0
        g_support = eq_live_count
    else:
        is_scaled = True
        g_mid = 0.5 * (gl + gh)
        g_support = sup

    is_growth = is_scaled and g_mid > 1.0
    is_decayed = is_scaled and g_mid < 1.0

    # Classify unmoved vs moved according to verified ULP rule:
    # - g == 1: 0 ULP exact (after casting parent to target storage dtype)
    # - g != 1: <= slack ULP from round_target(g * b); do NOT auto-classify eq rows as unmoved when g != 1!
    if not is_scaled:
        unmoved_mask = eq
        ambiguous_mask = (~eq) & live & (n_changed_raw > 0) & (n_changed_raw <= 63)
    else:
        # Exact zero-norm parent rows (b == 0) stay 0; non-zero equal or non-equal rows are tested uniformly against [gl, gh]
        zero_eq = eq & (bn == 0.0)
        unmoved_0ulp = zero_eq | ((lo0 < gh) & (hi0 > gl))
        unmoved_mask = zero_eq | ((lo1 < gh) & (hi1 > gl))
        ambiguous_mask = unmoved_mask & (~unmoved_0ulp) & live

    moved_mask = ~unmoved_mask
    n_moved = int(moved_mask.sum())
    n_unmoved = int(unmoved_mask.sum())
    n_unmoved_live = int((unmoved_mask & live).sum())
    n_ambiguous = int(ambiguous_mask.sum())

    # Guard 3: Frozen / uniform-scaled-only embeddings (0 moved rows)
    if n_moved == 0:
        frozen_note = (
            "Zero embedding rows moved relative to parent (embeddings were frozen during training)."
            if not is_scaled
            else f"Zero embedding rows moved beyond uniform scalar factor g in [{gl:.6f}, {gh:.6f}]."
        )
        return CensusReport(
            target=target_name,
            parent=parent_name,
            verdict="NOT_APPLICABLE_FROZEN",
            embed_key=embed_key,
            target_dtype=target_dtype,
            parent_dtype=parent_dtype,
            vocab_compared=V,
            hidden_dim=H,
            tie_evidence=tie_evidence,
            g_lo=round(gl, 8),
            g_hi=round(gh, 8),
            g_mid=round(g_mid, 8),
            g_support_rows=g_support,
            decay_integral_lo=round(-math.log(gh), 6) if 0.0 < gh < 1.0 else (0.0 if gh == 1.0 else None),
            decay_integral_hi=round(-math.log(gl), 6) if 0.0 < gl < 1.0 else (0.0 if gl == 1.0 else None),
            decay_visibility_floor=_BF16_DECAY_VISIBILITY_FLOOR,
            n_moved=0,
            n_unmoved=n_unmoved,
            n_unmoved_live=n_unmoved_live,
            n_junk_norm=n_junk,
            n_ambiguous=0,
            median_row_cos=med_cos,
            delta_top1_energy=None,
            delta_top4_energy=None,
            lr_range=None,
            vernier_quantum_median=None,
            n_low_occurrence_candidates=0,
            notes=[frozen_note],
            elapsed_sec=round(time.time() - t0, 2),
            streamed_mb=round(total_mb, 2),
            peak_rss_mb=_peak_rss_mb(),
        )

    # Guard 4: Low-rank non-training edit (SVD directly on moved live rows, checking top-1 AND top-4 energy!)
    delta_top1_energy: float | None = None
    delta_top4_energy: float | None = None
    notes: list[str] = []

    svd_deltas: list[np.ndarray] = []
    for gid in sorted(svd_rows):
        if moved_mask[gid] and live[gid]:
            a_r, b_r = svd_rows[gid]
            svd_deltas.append(a_r.astype(np.float64) - g_mid * b_r.astype(np.float64))

    # If scaled (g != 1) caused the general neq reservoir to capture mostly decayed rows, top up directly from moved live rows
    moved_live_ids = np.where(moved_mask & live)[0]
    if len(svd_deltas) < 64 and moved_live_ids.size >= 16:
        sample_m = moved_live_ids[:: max(1, int(moved_live_ids.size) // 256)][:256]
        by_chunk: dict[int, list[int]] = {}
        for gid in sample_m:
            c_start = (int(gid) // chunk_rows) * chunk_rows
            by_chunk.setdefault(c_start, []).append(int(gid))
        svd_deltas = []
        for c_start, gids in by_chunk.items():
            c_end = min(V, c_start + chunk_rows)
            a_c, _, b_c, mb_s = chunk_provider(c_start, c_end)
            total_mb += mb_s
            for gid in gids:
                loc = gid - c_start
                svd_deltas.append(a_c[loc].astype(np.float64) - g_mid * b_c[loc].astype(np.float64))

    n_svd_rows = len(svd_deltas)
    if n_svd_rows >= 16:
        mat = np.stack(svd_deltas, axis=0)
        gram = mat @ mat.T if mat.shape[0] <= mat.shape[1] else mat.T @ mat
        evals = np.maximum(np.linalg.eigvalsh(gram), 0.0)
        tot_e = float(evals.sum())
        if tot_e > 1e-30:
            delta_top1_energy = round(float(evals[-1] / tot_e), 5)
            k4 = min(4, int(evals.size))
            delta_top4_energy = round(float(evals[-k4:].sum() / tot_e), 5)
    else:
        notes.append(f"Low-rank edit SVD guard skipped (only {n_svd_rows} moved live rows; requires >= 16).")

    is_low_rank_edit = (delta_top1_energy is not None and delta_top1_energy > 0.50) or (
        n_svd_rows >= 64 and H >= 64 and delta_top4_energy is not None and delta_top4_energy > 0.70
    )
    if is_low_rank_edit:
        return CensusReport(
            target=target_name,
            parent=parent_name,
            verdict="NOT_APPLICABLE_LOW_RANK_EDIT",
            embed_key=embed_key,
            target_dtype=target_dtype,
            parent_dtype=parent_dtype,
            vocab_compared=V,
            hidden_dim=H,
            tie_evidence=tie_evidence,
            g_lo=round(gl, 8),
            g_hi=round(gh, 8),
            g_mid=round(g_mid, 8),
            g_support_rows=g_support,
            decay_integral_lo=round(-math.log(gh), 6) if 0.0 < gh < 1.0 else None,
            decay_integral_hi=round(-math.log(gl), 6) if 0.0 < gl < 1.0 else None,
            decay_visibility_floor=_BF16_DECAY_VISIBILITY_FLOOR,
            n_moved=n_moved,
            n_unmoved=n_unmoved,
            n_unmoved_live=n_unmoved_live,
            n_junk_norm=n_junk,
            n_ambiguous=n_ambiguous,
            median_row_cos=med_cos,
            delta_top1_energy=delta_top1_energy,
            delta_top4_energy=delta_top4_energy,
            lr_range=None,
            vernier_quantum_median=None,
            n_low_occurrence_candidates=0,
            issue_tags=[f"LOW_RANK_EMBEDDING_EDIT(top1={delta_top1_energy},top4={delta_top4_energy})"],
            notes=[
                f"Moved embedding deltas are concentrated in a low-rank subspace (top1={delta_top1_energy:.3f}, top4={delta_top4_energy:.3f}), "
                "consistent with rank-1..4 weight editing (e.g. abliteration) rather than token-sparse SGD/Adam fine-tuning."
            ],
            elapsed_sec=round(time.time() - t0, 2),
            streamed_mb=round(total_mb, 2),
            peak_rss_mb=_peak_rss_mb(),
        )

    # If g != 1.0, compute scalar-corrected displacement/kurtosis/vernier over moved rows
    if is_scaled:
        dnorm = np.zeros(V, dtype=np.float64)
        kurt = np.full(V, np.nan, dtype=np.float64)
        vern = np.full(V, np.nan, dtype=np.float64)

        def _decay_stats_chunk(s: int) -> float:
            e = min(V, s + chunk_rows)
            m_loc = np.where(moved_mask[s:e])[0]
            if m_loc.size == 0:
                return 0.0
            a_arr, _, b_arr, mb2 = chunk_provider(s, e)
            a_sub = a_arr[m_loc].astype(np.float64)
            b_sub = b_arr[m_loc].astype(np.float64)
            dl = a_sub - g_mid * b_sub
            g_ix = s + m_loc
            dnorm[g_ix] = np.linalg.norm(dl, axis=1)
            m2 = np.mean(dl * dl, axis=1)
            m4 = np.mean((dl * dl) ** 2, axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                kurt[g_ix] = np.where(m2 > 1e-30, m4 / (m2 * m2), np.nan)
            ab_sub = np.abs(b_arr[m_loc])
            fine_mask = (ab_sub >= (2.0 ** -10)) & (ab_sub < (2.0 ** -8))
            for k_loc, g_row in enumerate(g_ix):
                fm = fine_mask[k_loc]
                if int(fm.sum()) >= 16:
                    nz = np.abs(dl[k_loc][fm])
                    nz = nz[nz > 0.0]
                    if nz.size >= 16:
                        vern[g_row] = float(np.median(nz))
            return mb2

        if workers > 1 and len(starts) > 1:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                total_mb += float(sum(ex.map(_decay_stats_chunk, starts)))
        else:
            total_mb += float(sum(_decay_stats_chunk(s) for s in starts))
    else:
        dnorm = dnorm_g1
        kurt = kurt_g1
        vern = vern_g1

    # Guard 6: Insufficient unmoved live rows
    if n_unmoved_live < min_unmoved_live:
        verdict = "INCONCLUSIVE_NO_FLOOR"
        notes.append(
            f"Only {n_unmoved_live} unmoved live rows found (< {min_unmoved_live}); cannot establish a reliable unmoved floor "
            "(embeddings may be tied, almost fully covered, drifted beyond rounding slack, or compared against the wrong parent)."
        )
    elif is_growth:
        verdict = "CENSUS_SCALAR_SCALED"
        notes.append(
            f"Unmoved live rows follow uniform scalar growth g in [{gl:.6f}, {gh:.6f}] (> 1.0) rather than AdamW weight decay."
        )
    elif is_decayed:
        verdict = "CENSUS_DECAY_CORRECTED"
    else:
        verdict = "CENSUS_EXACT"

    def _tok_label(tid: int) -> str:
        raw_t = id_to_tok.get(tid)
        if raw_t is None:
            return f"<id:{tid}>"
        return _decode_vocab_token(raw_t)

    # Low-occurrence flat-quantum candidates (kurtosis < 1.2 after subtracting g * b)
    low_occ_mask = moved_mask & live & np.isfinite(kurt) & (kurt < 1.2)
    low_occ_ids = np.where(low_occ_mask)[0]
    n_low_occ = int(low_occ_ids.size)

    vern_vals = vern[low_occ_mask & np.isfinite(vern)]
    vern_med: float | None = None
    lr_range: list[float] | None = None
    if vern_vals.size >= 5 and verdict != "INCONCLUSIVE_NO_FLOOR":
        vern_med = float(np.median(vern_vals))
        lr_range = [round(vern_med / 31.8, 9), round(vern_med / 5.2, 9)]

    eff_top_k = max(0, int(top_k))
    low_occ_records: list[CensusTokenRecord] = []
    if n_low_occ > 0 and eff_top_k > 0:
        order_lo = low_occ_ids[np.argsort(kurt[low_occ_ids])]
        for tid in order_lo:
            tid_i = int(tid)
            lbl = _tok_label(tid_i)
            if id_to_tok and ("\ufffd" in lbl or not lbl.strip()):
                continue
            low_occ_records.append(
                CensusTokenRecord(
                    token_id=tid_i,
                    token=lbl,
                    disp_norm=round(float(dnorm[tid_i]), 6),
                    kurtosis=round(float(kurt[tid_i]), 4),
                    vernier_med_abs=round(float(vern[tid_i]), 8) if np.isfinite(vern[tid_i]) else None,
                    n_changed_coords=int(n_changed_raw[tid_i]),
                    status="LOW_OCCURRENCE_CANDIDATE",
                )
            )
            if len(low_occ_records) >= eff_top_k:
                break

    # Top disproportionate tokens (corrected for token-ID rank via rolling local median)
    local_med = _rolling_local_median(dnorm, moved_mask & live, window=min(512, max(64, V // 20)))
    ratio = np.full(V, np.nan, dtype=np.float64)
    good_r = moved_mask & live & np.isfinite(local_med) & (local_med > 1e-12)
    ratio[good_r] = dnorm[good_r] / local_med[good_r]

    top_disp_records: list[CensusTokenRecord] = []
    cand_disp = np.where(good_r)[0]
    if cand_disp.size > 0 and eff_top_k > 0:
        order_disp = cand_disp[np.argsort(ratio[cand_disp])[::-1]]
        for tid in order_disp:
            tid_i = int(tid)
            lbl = _tok_label(tid_i)
            if id_to_tok and not _is_readable_vocab_token(lbl) and not (lbl.startswith("<") and lbl.endswith(">")):
                continue
            top_disp_records.append(
                CensusTokenRecord(
                    token_id=tid_i,
                    token=lbl,
                    disp_norm=round(float(dnorm[tid_i]), 6),
                    disp_ratio_vs_local_med=round(float(ratio[tid_i]), 3),
                    kurtosis=round(float(kurt[tid_i]), 4) if np.isfinite(kurt[tid_i]) else None,
                    vernier_med_abs=round(float(vern[tid_i]), 8) if np.isfinite(vern[tid_i]) else None,
                    n_changed_coords=int(n_changed_raw[tid_i]),
                    status="MOVED",
                )
            )
            if len(top_disp_records) >= eff_top_k:
                break

    unmoved_live_ids = np.where(unmoved_mask & live)[0]
    unmoved_sample: list[dict[str, Any]] = []
    if unmoved_live_ids.size > 0 and eff_top_k > 0:
        step_u = max(1, int(unmoved_live_ids.size) // max(1, eff_top_k * 3))
        for tid in unmoved_live_ids[::step_u]:
            tid_i = int(tid)
            lbl = _tok_label(tid_i)
            if id_to_tok and ("\ufffd" in lbl or not lbl.strip()):
                continue
            unmoved_sample.append({"token_id": tid_i, "token": lbl})
            if len(unmoved_sample) >= eff_top_k:
                break

    # Explicit user-requested token probes (preserve invalid/unknown queries cleanly instead of dropping!)
    probe_out: list[dict[str, Any]] = []
    n_invalid_probes = 0
    for query_str, tid_opt in probe_specs:
        if tid_opt is None:
            n_invalid_probes += 1
            probe_out.append(
                {
                    "query": query_str,
                    "token_id": None,
                    "token": None,
                    "status": "NOT_IN_VOCAB",
                    "live_row": None,
                    "low_occurrence_candidate": False,
                    "disp_norm": None,
                    "disp_ratio_vs_local_med": None,
                    "kurtosis": None,
                    "n_changed_coords": None,
                }
            )
            continue
        tid = int(tid_opt)
        if tid < 0 or tid >= V:
            n_invalid_probes += 1
            probe_out.append(
                {
                    "query": query_str,
                    "token_id": tid,
                    "token": None,
                    "status": "OUT_OF_RANGE",
                    "live_row": None,
                    "low_occurrence_candidate": False,
                    "disp_norm": None,
                    "disp_ratio_vs_local_med": None,
                    "kurtosis": None,
                    "n_changed_coords": None,
                }
            )
            continue
        is_mv = bool(moved_mask[tid])
        is_amb = bool(ambiguous_mask[tid])
        is_lo = bool(low_occ_mask[tid])
        if verdict == "INCONCLUSIVE_NO_FLOOR":
            status = "INCONCLUSIVE"
        else:
            status = "AMBIGUOUS" if is_amb else ("MOVED" if is_mv else "UNMOVED")
        probe_out.append(
            {
                "query": query_str,
                "token_id": tid,
                "token": _tok_label(tid),
                "status": status,
                "live_row": bool(live[tid]),
                "low_occurrence_candidate": is_lo if verdict != "INCONCLUSIVE_NO_FLOOR" else False,
                "disp_norm": round(float(dnorm[tid]), 6),
                "disp_ratio_vs_local_med": round(float(ratio[tid]), 3) if np.isfinite(ratio[tid]) else None,
                "kurtosis": round(float(kurt[tid]), 4) if np.isfinite(kurt[tid]) else None,
                "n_changed_coords": int(n_changed_raw[tid]),
            }
        )
    if n_invalid_probes > 0:
        notes.append(f"{n_invalid_probes} requested token probe(s) were not in vocabulary or out of range [0..{V - 1}].")

    notes.append(
        "'MOVED' means the token received non-zero embedding gradient (causal masking leaves tokens after the last loss label unmoved)."
    )
    if not is_scaled:
        notes.append(
            f"g == 1.0 does not rule out small weight decay below the BF16 rounding visibility floor (~{_BF16_DECAY_VISIBILITY_FLOOR:.4f})."
        )
    elif is_decayed:
        notes.append(
            f"Scalar decay g in [{gl:.6f}, {gh:.6f}] ({g_support} live support rows); moved rows classified beyond rounding slack. "
            "Decay integral -ln(g) is approximate (~6% BF16 rounding drift)."
        )
    if lr_range is not None:
        notes.append(
            f"Order-of-magnitude LR range [{lr_range[0]:.2e}, {lr_range[1]:.2e}] from {int(vern_vals.size)} flat-quantum rows "
            "(conversion factor depends on beta2, step schedule, and epochs; not a point estimate)."
        )
    if n_ambiguous > 0:
        notes.append(
            f"{n_ambiguous} live rows sit in the borderline region "
            + ("(1-63 changed coordinates)." if not is_scaled else "(within rounding slack of scaled parent but not 0 ULP).")
        )
    notes.append(
        "Requires the exact immediate training parent; wrong parent or multi-stage lineage reports the union of all intermediate stages."
    )

    dec_lo = round(-math.log(gh), 6) if 0.0 < gh < 1.0 else (0.0 if gh == 1.0 else None)
    dec_hi = round(-math.log(gl), 6) if 0.0 < gl < 1.0 else (0.0 if gl == 1.0 else None)

    return CensusReport(
        target=target_name,
        parent=parent_name,
        verdict=verdict,
        embed_key=embed_key,
        target_dtype=target_dtype,
        parent_dtype=parent_dtype,
        vocab_compared=V,
        hidden_dim=H,
        tie_evidence=tie_evidence,
        g_lo=round(gl, 8),
        g_hi=round(gh, 8),
        g_mid=round(g_mid, 8),
        g_support_rows=g_support,
        decay_integral_lo=dec_lo,
        decay_integral_hi=dec_hi,
        decay_visibility_floor=_BF16_DECAY_VISIBILITY_FLOOR,
        n_moved=n_moved,
        n_unmoved=n_unmoved,
        n_unmoved_live=n_unmoved_live,
        n_junk_norm=n_junk,
        n_ambiguous=n_ambiguous,
        median_row_cos=med_cos,
        delta_top1_energy=delta_top1_energy,
        delta_top4_energy=delta_top4_energy,
        lr_range=lr_range,
        vernier_quantum_median=round(vern_med, 8) if vern_med is not None else None,
        n_low_occurrence_candidates=n_low_occ,
        low_occurrence_candidates=low_occ_records,
        top_disproportionate=top_disp_records,
        unmoved_sample=unmoved_sample,
        probe_tokens=probe_out,
        issue_tags=[],
        notes=notes,
        elapsed_sec=round(time.time() - t0, 2),
        streamed_mb=round(total_mb, 2),
        peak_rss_mb=_peak_rss_mb(),
    )


# ---------------------------------------------------------------------------
# Remote / local checkpoint entry point (census_hf)
# ---------------------------------------------------------------------------

def _config_tie_flag(cfg: dict[str, Any]) -> bool:
    if bool(cfg.get("tie_word_embeddings", False)):
        return True
    tc = cfg.get("text_config")
    return isinstance(tc, dict) and bool(tc.get("tie_word_embeddings", False))


def _detect_tied_embeddings(
    t_src: _ArchSource,
    p_src: _ArchSource,
    embed_key: str,
    lm_head_key: str,
    vocab_size: int,
) -> tuple[str | None, float]:
    """Detect tied embeddings via config flag (incl. text_config), absent lm_head key, or 8x8 row probes."""
    if _config_tie_flag(t_src.config) or _config_tie_flag(p_src.config):
        return "CONFIG", 0.0

    t_lm_key = t_src.resolve_key(lm_head_key)
    p_lm_key = p_src.resolve_key(lm_head_key)
    if t_lm_key is None or p_lm_key is None:
        return "NO_LM_HEAD_KEY", 0.0

    t_emb_meta = t_src.get_tensor_meta(embed_key)
    t_lm_meta = t_src.get_tensor_meta(lm_head_key)
    if (
        t_emb_meta is None
        or t_lm_meta is None
        or len(t_emb_meta[1]) != 2
        or len(t_lm_meta[1]) != 2
        or t_emb_meta[1][1] != t_lm_meta[1][1]
    ):
        return None, 0.0

    probe_v = min(vocab_size, int(t_lm_meta[1][0]))
    if probe_v < 8:
        return None, 0.0
    offsets = sorted({int(x) for x in np.linspace(0, probe_v - 8, 8)})
    mb_tot = 0.0
    all_equal = True
    for off in offsets:
        raw_e, dt_e, sh_e, mb_e = t_src.load_slice_raw(embed_key, max_rows=8, row_offset=off)
        raw_l, dt_l, sh_l, mb_l = t_src.load_slice_raw(lm_head_key, max_rows=8, row_offset=off)
        mb_tot += mb_e + mb_l
        if dt_e == dt_l and sh_e == sh_l:
            if raw_e != raw_l:
                all_equal = False
                break
        else:
            # Cast higher-precision tensor to coarser dtype so F32 embed vs BF16 tied copy is caught!
            ae, _ = _decode_raw_rows(raw_e, dt_e, sh_e)
            al, _ = _decode_raw_rows(raw_l, dt_l, sh_l)
            coarser = dt_e if _DTYPE_PRECISION_RANK.get(dt_e, 2) <= _DTYPE_PRECISION_RANK.get(dt_l, 2) else dt_l
            if not np.array_equal(_cast_to_storage_dtype(ae, coarser), _cast_to_storage_dtype(al, coarser)):
                all_equal = False
                break
    if all_equal:
        return "BITWISE", mb_tot
    return None, mb_tot


def census_hf(
    target: str,
    parent: str,
    *,
    embed_key: str = "model.embed_tokens.weight",
    lm_head_key: str = "lm_head.weight",
    revision: str = "main",
    parent_revision: str = "main",
    chunk_rows: int = 1024,
    workers: int = 3,
    top_k: int = 25,
    tokens: list[str] | None = None,
    token_ids: list[int] | None = None,
    min_unmoved_live: int = 64,
) -> CensusReport:
    """Run the Adam Embedding Ledger across two local or HF safetensors checkpoints.

    Streams ``embed_tokens`` in bounded chunks (``chunk_rows=1024`` by default) over
    commit-pinned HTTP Range requests without downloading full model shards.
    """
    t0 = time.time()
    t_src = _ArchSource(target, revision=revision)
    p_src = _ArchSource(parent, revision=parent_revision)

    if t_src.kind in ("hf_gguf", "local_gguf") or p_src.kind in ("hf_gguf", "local_gguf"):
        raise ValueError("census-hf requires safetensors checkpoints (GGUF is not supported).")

    if t_src.is_tensor_mlx(embed_key) or p_src.is_tensor_mlx(embed_key) or t_src.is_tensor_awq(embed_key) or p_src.is_tensor_awq(embed_key):
        raise ValueError("census-hf requires unquantized float embedding tensors (BF16/F16/F32/F64).")

    t_meta = t_src.get_tensor_meta(embed_key)
    p_meta = p_src.get_tensor_meta(embed_key)
    t_dtype = t_meta[0] if t_meta is not None else None
    p_dtype = p_meta[0] if p_meta is not None else None
    t_shape = t_meta[1] if t_meta is not None else t_src.get_shape(embed_key)
    p_shape = p_meta[1] if p_meta is not None else p_src.get_shape(embed_key)

    if t_shape is None or p_shape is None or len(t_shape) != 2 or len(p_shape) != 2:
        return _empty_report(
            target=target,
            parent=parent,
            verdict="INSUFFICIENT_TENSORS",
            embed_key=embed_key,
            target_dtype=t_dtype,
            parent_dtype=p_dtype,
            issue_tags=[f"MISSING_TENSOR({embed_key})"],
            notes=[f"Could not locate 2D embedding tensor {embed_key!r} in both checkpoints."],
            target_commit=t_src.resolved_commit,
            parent_commit=p_src.resolved_commit,
            t0=t0,
        )

    if t_dtype not in _SUPPORTED_FLOAT_DTYPES or p_dtype not in _SUPPORTED_FLOAT_DTYPES:
        raise ValueError(
            f"census-hf requires float embeddings (BF16/F16/F32/F64); got {t_dtype!r} vs {p_dtype!r}."
        )

    if int(t_shape[1]) != int(p_shape[1]) or int(t_shape[0]) <= 0 or int(p_shape[0]) <= 0 or int(t_shape[1]) <= 0:
        return _empty_report(
            target=target,
            parent=parent,
            verdict="SHAPE_MISMATCH",
            embed_key=embed_key,
            target_dtype=t_dtype,
            parent_dtype=p_dtype,
            issue_tags=[f"SHAPE_MISMATCH({embed_key}({t_shape} vs {p_shape}))"],
            target_commit=t_src.resolved_commit,
            parent_commit=p_src.resolved_commit,
            t0=t0,
        )

    V = min(int(t_shape[0]), int(p_shape[0]))
    H = int(t_shape[1])

    # Guard 2: Tied embeddings (before streaming the full embedding matrix!)
    tie_ev, tie_mb = _detect_tied_embeddings(t_src, p_src, embed_key, lm_head_key, V)
    if tie_ev is not None:
        return _empty_report(
            target=target,
            parent=parent,
            verdict="NOT_APPLICABLE_TIED",
            embed_key=embed_key,
            target_dtype=t_dtype,
            parent_dtype=p_dtype,
            vocab_compared=V,
            hidden_dim=H,
            tie_evidence=tie_ev,
            notes=[
                f"Embeddings are tied ({tie_ev}); softmax output gradients touch every row so exact seen/unseen census does not apply."
            ],
            target_commit=t_src.resolved_commit,
            parent_commit=p_src.resolved_commit,
            t0=t0,
            streamed_mb=tie_mb,
            coverage={"embed_key": embed_key, "target_shape": t_shape, "parent_shape": p_shape},
        )

    # Fast pre-flight parent check (8 evenly-spaced 32-row probes = ~2 MB)
    pre_mb = tie_mb
    min_dist = 16 if H >= 64 else max(2, H // 4)
    if V >= 256:
        pre_cos: list[float] = []
        pre_non_finite = False
        for off in sorted({int(x) for x in np.linspace(0, V - 32, 8)}):
            ra, dta, sha, mba = t_src.load_slice_raw(embed_key, max_rows=32, row_offset=off)
            rb, dtb, shb, mbb = p_src.load_slice_raw(embed_key, max_rows=32, row_offset=off)
            pre_mb += mba + mbb
            af, _ = _decode_raw_rows(ra, dta, sha)
            bf, _ = _decode_raw_rows(rb, dtb, shb)
            if not (np.isfinite(af).all() and np.isfinite(bf).all()):
                pre_non_finite = True
                break
            a64, b64 = af.astype(np.float64), bf.astype(np.float64)
            an, bn_p = np.linalg.norm(a64, axis=1), np.linalg.norm(b64, axis=1)
            d_cnt = _distinct_mantissa_count(bf)
            lv = (bn_p > 1e-3) & (d_cnt >= min_dist) & (an > 1e-12)
            if lv.any():
                c_vals = (a64[lv] * b64[lv]).sum(axis=1) / (an[lv] * bn_p[lv])
                pre_cos.extend(c_vals.tolist())
        if pre_non_finite:
            return _empty_report(
                target=target,
                parent=parent,
                verdict="NON_FINITE_WEIGHTS",
                embed_key=embed_key,
                target_dtype=t_dtype,
                parent_dtype=p_dtype,
                vocab_compared=V,
                hidden_dim=H,
                issue_tags=["NON_FINITE_WEIGHTS"],
                target_commit=t_src.resolved_commit,
                parent_commit=p_src.resolved_commit,
                t0=t0,
                streamed_mb=pre_mb,
            )
        if len(pre_cos) >= 64:
            pre_med = float(np.median(pre_cos))
            if pre_med < 0.85:
                return _empty_report(
                    target=target,
                    parent=parent,
                    verdict="PARENT_MISMATCH",
                    embed_key=embed_key,
                    target_dtype=t_dtype,
                    parent_dtype=p_dtype,
                    vocab_compared=V,
                    hidden_dim=H,
                    median_row_cos=round(pre_med, 6),
                    issue_tags=[f"PARENT_MISMATCH(preflight_median_row_cos={pre_med:.4f})"],
                    notes=[
                        "Preflight probe median live row cosine is below 0.85; aborted before streaming full embedding matrix."
                    ],
                    target_commit=t_src.resolved_commit,
                    parent_commit=p_src.resolved_commit,
                    t0=t0,
                    streamed_mb=pre_mb,
                )

    # Check any extra target rows beyond parent vocab for non-finiteness
    eff_chunk = max(64, int(chunk_rows))
    if int(t_shape[0]) > V:
        for s_ext in range(V, int(t_shape[0]), eff_chunk):
            take_ext = min(eff_chunk, int(t_shape[0]) - s_ext)
            ra_e, dta_e, sha_e, mba_e = t_src.load_slice_raw(embed_key, max_rows=take_ext, row_offset=s_ext)
            pre_mb += mba_e
            af_e, _ = _decode_raw_rows(ra_e, dta_e, sha_e)
            if not np.isfinite(af_e).all():
                return _empty_report(
                    target=target,
                    parent=parent,
                    verdict="NON_FINITE_WEIGHTS",
                    embed_key=embed_key,
                    target_dtype=t_dtype,
                    parent_dtype=p_dtype,
                    vocab_compared=V,
                    hidden_dim=H,
                    issue_tags=["NON_FINITE_WEIGHTS"],
                    notes=[f"Non-finite values found in extra target embedding rows [{s_ext}..{s_ext + take_ext - 1}]."],
                    target_commit=t_src.resolved_commit,
                    parent_commit=p_src.resolved_commit,
                    t0=t0,
                    streamed_mb=pre_mb,
                )

    # Load tokenizer vocabulary (zero external dependencies; commit-pinned on remote repos)
    vocab: dict[str, int] = {}
    for src, repo_str, rev in (
        (t_src, target, t_src.resolved_commit or revision),
        (p_src, parent, p_src.resolved_commit or parent_revision),
    ):
        try:
            vocab = load_vocab_lookup(
                repo_str,
                revision=rev,
                index=src.remote_idx,
            )
            if vocab:
                break
        except RuntimeError:
            raise
        except Exception:
            continue
    id_to_tok = {int(tid): tok for tok, tid in vocab.items()}

    # Resolve user-requested probes, preserving NOT_IN_VOCAB / OUT_OF_RANGE instead of dropping!
    probe_specs: list[tuple[str, int | None]] = []
    seen_probe_ids: set[int] = set()
    if tokens:
        for q in tokens:
            hit = _resolve_vocab_token(vocab, q)
            if hit is None:
                probe_specs.append((q, None))
            else:
                tid_i = int(hit[1])
                if tid_i not in seen_probe_ids:
                    probe_specs.append((q, tid_i))
                    seen_probe_ids.add(tid_i)
    if token_ids:
        for tid in token_ids:
            tid_i = int(tid)
            if tid_i not in seen_probe_ids:
                probe_specs.append((f"id:{tid_i}", tid_i))
                seen_probe_ids.add(tid_i)

    eff_workers = 1 if (t_src.kind == "local_safetensors" and p_src.kind == "local_safetensors") else max(1, int(workers))

    def _chunk_provider(s: int, e: int) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, float]:
        n_rows = e - s
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                ra, dta, sha, mba = t_src.load_slice_raw(embed_key, max_rows=n_rows, row_offset=s)
                rb, dtb, shb, mbb = p_src.load_slice_raw(embed_key, max_rows=n_rows, row_offset=s)
                af, au = _decode_raw_rows(ra, dta, sha)
                bf, _ = _decode_raw_rows(rb, dtb, shb)
                return af, au, bf, mba + mbb
            except RuntimeError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt == 3:
                    raise
                time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"Failed streaming chunk [{s}:{e}]: {last_exc}")

    rep = _run_census_engine(
        V=V,
        H=H,
        chunk_provider=_chunk_provider,
        target_name=target,
        parent_name=parent,
        embed_key=embed_key,
        target_dtype=t_dtype,
        parent_dtype=p_dtype,
        tie_evidence=None,
        id_to_tok=id_to_tok,
        probe_specs=probe_specs,
        top_k=top_k,
        min_unmoved_live=min_unmoved_live,
        chunk_rows=eff_chunk,
        workers=eff_workers,
        t0=t0,
    )
    if int(t_shape[0]) != int(p_shape[0]):
        rep.notes.append(
            f"Vocab sizes differ ({t_shape[0]} vs {p_shape[0]}); analyzed shared prefix rows 0..{V - 1}."
        )
    rep.target_commit = t_src.resolved_commit
    rep.parent_commit = p_src.resolved_commit
    rep.streamed_mb = round(rep.streamed_mb + pre_mb, 2)
    rep.coverage = {
        "embed_key": embed_key,
        "target_dtype": t_dtype,
        "parent_dtype": p_dtype,
        "target_vocab_shape": t_shape,
        "parent_vocab_shape": p_shape,
        "chunk_rows": eff_chunk,
        "workers": eff_workers,
        "vocab_loaded": bool(vocab),
    }
    return rep
