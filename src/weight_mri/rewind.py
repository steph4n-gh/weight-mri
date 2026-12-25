"""Weight MRI v0.8.0 — PEFT LoRA Initialization Rewinding (``rewind-hf``).

Recovers the exact PyTorch CPU MT19937 Kaiming-Uniform initialization ``A_0`` of a PEFT
LoRA adapter — either by fast FFT seed scanning (for common/user-supplied seeds) or by
solving MT19937 over GF(2) from reliable sign bits of trained ``lora_A`` entries without
knowing the seed (~0.30s with bundled C99 M4RI accelerator, ~5s pure-NumPy fallback) —
then subtracts ``c * A_0`` to isolate the denoised learned input update ``dA = A - c * A_0``.

Capabilities:
1. **Exact Seed & State Recovery (``rewind_hf``):** Recovers either the exact integer seed
   (and extra RNG draw offset) or the 624-word MT19937 internal state, verified against
   held-out modules (e.g., ``down_proj``) never shown to the solver.
2. **Uniform-Kurtosis Gauge-Laundering Detection:** Measures per-module Pearson kurtosis
   against the analytic Haar-rotation expectation ``3 - 3.6/(r + 2)``, flagging dense
   orthogonal rotations or undeclared non-uniform initializations while never firing on
   heavy-tailed single modules or declared ``init_lora_weights="gaussian"`` adapters.
3. **Layer-0 Denoised Input Decoding (``--decode-input``):** Projects ``dA = A - c * A_0``
   onto base-whitened Layer-0 ``RMSNorm(embed_tokens) * gamma_0`` (chunked on CPU) against
   a calibrated 128-trial Haar-random orthogonal-rotation null, surfacing training-input
   vocabulary (prompts, system prompts, triggers, and autoregressive output inputs).
4. **Zero-Perturbation Birth-Certificate Lineage (``--verify-seed`` / ``verify_merged_birth_cert``):**
   Verifies a claimed initialization seed on unmerged PEFT LoRAs or BF16-merged checkpoints
   via ``rowspan(A_0)`` canonical-correlation overlap against a random-seed null.
"""
from __future__ import annotations

import ctypes
from dataclasses import asdict, dataclass, field
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

import numpy as np
import torch

from .archaeology import _ArchSource
from .autopsy import _is_gemma_rmsnorm, load_vocab_lookup
from .lora import (
    _LoraSource,
    _decode_vocab_token,
    _is_readable_vocab_token,
    _parse_peft_inventory,
    _validate_adapter_config,
)


MT_N = 624
MT_M = 397
NV = 19968
NW = 312
W = 313
MAX_NULL_DIM = 10

# Canonical PEFT module creation order inside each transformer layer (named_modules() traversal).
# Fused qkv_proj precedes o_proj (Phi-3/3.5/4, InternLM); gate_up_proj precedes down_proj.
_PEFT_MODULE_ORDER: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "qkv_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "gate_up_proj",
    "down_proj",
    "c_attn",
    "attn.c_proj",
    "c_fc",
    "mlp.c_proj",
    "c_proj",
)

# Layer-0 modules whose input is the token residual stream (after input_layernorm or post_attention_layernorm)
_L0_ATTN_IN_MODS = frozenset({"q_proj", "k_proj", "v_proj", "qkv_proj", "c_attn"})
_L0_MLP_IN_MODS = frozenset({"gate_proj", "up_proj", "gate_up_proj", "c_fc"})

# Default fast seed list (covers >60% of wild HF PEFT adapters in <0.3s)
_DEFAULT_SEEDS: tuple[int, ...] = tuple(
    dict.fromkeys(
        list(range(0, 256))
        + [
            314, 420, 777, 1000, 1024, 1234, 1337, 2020, 2021, 2022, 2023, 2024, 2025, 2026, 2027,
            3407, 4242, 7777, 8888, 9999, 12345, 31415, 42069, 65537, 123456, 271828, 314159,
            1234567, 20240101, 20250101, 20260101, 20261111,
        ]
    )
)

_C_SOLVER_LOCK = threading.Lock()
_C_SOLVER_LIB: ctypes.CDLL | None = None
_C_SOLVER_CHECKED: bool = False
_C_SOLVER_PTHREADS: bool = False


# ---------------------------------------------------------------------------
# Report dataclasses
# ---------------------------------------------------------------------------

@dataclass
class RewindModuleRecord:
    layer: int
    module: str
    rank: int
    in_dim: int
    out_dim: int
    stream_offset: int
    held_out: bool
    rho: float | None = None
    scale_c: float | None = None
    drift_ratio: float | None = None
    kurtosis: float | None = None
    std_ratio: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RewindInputDecodeResult:
    base_model: str
    base_commit: str | None
    modules_used: list[str]
    vocab_size: int
    raw_max_z: float
    rewound_max_z: float
    z_gain_ratio: float
    null_trials: int
    null_max_z_p95: float
    null_max_z_p99: float
    signal_significant: bool
    raw_top_tokens: list[dict[str, Any]] = field(default_factory=list)
    rewound_top_tokens: list[dict[str, Any]] = field(default_factory=list)
    delta_top_tokens: list[dict[str, Any]] = field(default_factory=list)
    streamed_base_mb: float = 0.0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RewindReport:
    target: str
    verdict: str
    method: str | None
    solver_backend: str | None
    init_lora_weights_declared: Any
    recovered_seed: int | None
    extra_draws: int | None
    state_sha256: str | None
    gf2_rank: int | None
    gf2_consistent: int | None
    gf2_inconsistent: int | None
    mean_rho: float | None
    heldout_rho: float | None
    median_scale_c: float | None
    median_drift_ratio: float | None
    min_kurtosis: float | None
    median_kurtosis: float | None
    max_kurtosis: float | None
    median_std_ratio: float | None
    expected_rotated_kurtosis: float | None
    n_modules_sampled: int
    n_elements_pooled: int
    verified_seed: int | None = None
    verify_seed_match: bool | None = None
    verify_seed_rho: float | None = None
    verify_seed_z: float | None = None
    modules: list[RewindModuleRecord] = field(default_factory=list)
    input_decode: RewindInputDecodeResult | None = None
    issue_tags: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    resolved_commit: str | None = None
    elapsed_sec: float = 0.0
    streamed_mb: float = 0.0
    coverage: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["modules"] = [m.to_dict() for m in self.modules]
        if self.input_decode is not None:
            d["input_decode"] = self.input_decode.to_dict()
        return d


@dataclass
class BirthCertReport:
    merged_model: str
    base_model: str
    verdict: str
    seed: int
    layer: int
    module: str
    rank: int
    in_dim: int
    out_dim: int
    overlap: float
    chance_overlap: float
    null_mean: float
    null_std: float
    z_score: float
    delta_rel_norm: float
    null_trials: int
    merged_commit: str | None = None
    base_commit: str | None = None
    elapsed_sec: float = 0.0
    streamed_mb: float = 0.0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Bit-exact PyTorch CPU MT19937 seeding & Kaiming-Uniform reconstruction
# ---------------------------------------------------------------------------

def pytorch_mt19937_state(seed: int) -> np.ndarray:
    """Reproduce PyTorch ``at::mt19937_engine::seed(uint64_t)`` state array bit-for-bit."""
    s = np.zeros(MT_N, dtype=np.uint32)
    s[0] = np.uint32(int(seed) & 0xFFFFFFFF)
    for i in range(1, MT_N):
        prev = int(s[i - 1])
        s[i] = np.uint32((1812433253 * (prev ^ (prev >> 30)) + i) & 0xFFFFFFFF)
    return s


def mt19937_raw_from_seed(seed: int, n_draws: int) -> np.ndarray:
    """Generate ``n_draws`` raw uint32 MT19937 outputs matching ``torch.Generator().manual_seed(seed)``."""
    bg = np.random.MT19937()
    # PyTorch initializes pos=MT_N so the first draw twists the seeded array once before tempering.
    bg.state = {"bit_generator": "MT19937", "state": {"key": pytorch_mt19937_state(seed), "pos": MT_N}}
    return bg.random_raw(int(n_draws)).astype(np.uint32)


def mt19937_raw_from_state(key_u32: np.ndarray, n_draws: int) -> np.ndarray:
    """Generate ``n_draws`` raw uint32 MT19937 outputs starting at stream position 0 of ``key_u32[624]``."""
    bg = np.random.MT19937()
    bg.state = {
        "bit_generator": "MT19937",
        "state": {"key": np.asarray(key_u32, dtype=np.uint32).copy(), "pos": 0},
    }
    return bg.random_raw(int(n_draws)).astype(np.uint32)


def kaiming_uniform_from_raw(raw_u32: np.ndarray, fan_in: int) -> np.ndarray:
    """Exact 0-ULP reconstruction of PyTorch ``nn.init.kaiming_uniform_(w, a=sqrt(5))``."""
    bound = math.sqrt(3.0) * (math.sqrt(2.0 / (1.0 + 5.0)) / math.sqrt(float(fan_in)))
    u = (raw_u32 & np.uint32(0xFFFFFF)).astype(np.float32) * np.float32(1.0 / float(1 << 24))
    return np.float32(bound) * (np.float32(2.0) * u - np.float32(1.0))


def uniform_m1_1_from_raw(raw_u32: np.ndarray) -> np.ndarray:
    """Convert raw uint32 MT19937 draws to ``Uniform[-1, 1)`` float32 (PyTorch 24-bit mantissa)."""
    u = (raw_u32 & np.uint32(0xFFFFFF)).astype(np.float32) * np.float32(1.0 / float(1 << 24))
    return np.float32(2.0) * u - np.float32(1.0)


# ---------------------------------------------------------------------------
# Pure-NumPy vectorized uint64 M4RI GF(2) solver (zero-compiler fallback)
# ---------------------------------------------------------------------------

def _temper_u32(y: np.ndarray) -> np.ndarray:
    y = y ^ (y >> np.uint32(11))
    y = y ^ ((y << np.uint32(7)) & np.uint32(0x9D2C5680))
    y = y ^ ((y << np.uint32(15)) & np.uint32(0xEFC60000))
    y = y ^ (y >> np.uint32(18))
    return y


def _compute_impulse_bitstreams(t_len: int) -> tuple[np.ndarray, np.ndarray]:
    t_len = max(t_len, 2 * MT_N)
    n_blocks = (t_len + MT_N - 1) // MT_N
    total_len = n_blocks * MT_N

    state = np.zeros((MT_N, 32), dtype=np.uint32)
    state[MT_N - 1] = np.uint32(1) << np.arange(32, dtype=np.uint32)

    g_words = (total_len + 63) // 64 + 2
    bits_all = np.zeros((total_len, 32), dtype=np.uint8)
    bits_all[MT_N - 1] = ((_temper_u32(state[MT_N - 1]) >> np.uint32(23)) & np.uint32(1)).astype(np.uint8)

    h_init = np.zeros((32, MT_N), dtype=np.uint32)
    h_init[:, 0] = state[MT_N - 1]

    u_mask = np.uint32(0x80000000)
    l_mask = np.uint32(0x7FFFFFFF)
    a_mat = np.uint32(0x9908B0DF)
    one = np.uint32(1)
    zero = np.uint32(0)

    for blk in range(1, n_blocks):
        y = (state[:227] & u_mask) | (state[1:228] & l_mask)
        state[:227] = state[397:] ^ (y >> one) ^ np.where((y & one) != zero, a_mat, zero)

        y = (state[227:454] & u_mask) | (state[228:455] & l_mask)
        state[227:454] = state[:227] ^ (y >> one) ^ np.where((y & one) != zero, a_mat, zero)

        y = (state[454:623] & u_mask) | (state[455:624] & l_mask)
        state[454:623] = state[227:396] ^ (y >> one) ^ np.where((y & one) != zero, a_mat, zero)

        y = (state[623] & u_mask) | (state[0] & l_mask)
        state[623] = state[396] ^ (y >> one) ^ np.where((y & one) != zero, a_mat, zero)

        if blk == 1:
            h_init[:, 1:] = state[: MT_N - 1].T

        off = blk * MT_N
        bits_all[off : off + MT_N] = ((_temper_u32(state) >> np.uint32(23)) & one).astype(np.uint8)

    packed_bytes = np.packbits(bits_all.T, axis=1, bitorder="little")
    g_arr = np.zeros((32, g_words), dtype=np.uint64)
    full_u64 = packed_bytes.shape[1] // 8
    g_arr[:, :full_u64] = np.ascontiguousarray(packed_bytes[:, : full_u64 * 8]).view(np.uint64)
    rem = packed_bytes.shape[1] - full_u64 * 8
    if rem:
        tmp = np.zeros((32, 8), dtype=np.uint8)
        tmp[:, :rem] = packed_bytes[:, full_u64 * 8 :]
        g_arr[:, full_u64] = tmp.view(np.uint64)[:, 0]
    return g_arr, h_init


def _build_gf2_matrix(g_arr: np.ndarray, act_pos: np.ndarray, act_rhs: np.ndarray) -> np.ndarray:
    m_rows = len(act_pos)
    mat = np.zeros((m_rows, W), dtype=np.uint64)
    wi = (act_pos >> 6).astype(np.intp)
    sh = (act_pos & 63).astype(np.uint64)
    rsh = np.uint64(64) - sh
    nonzero_sh = sh != np.uint64(0)
    mask48 = np.uint64(0x0000FFFFFFFFFFFF)

    for b in range(32):
        gb = g_arr[b]
        bit_off = b * MT_N
        w0 = bit_off >> 6
        bsh = np.uint64(bit_off & 63)
        brsh = np.uint64(64 - (bit_off & 63))
        for i in range(10):
            v = gb[wi + i] >> sh
            if np.any(nonzero_sh):
                v = np.where(nonzero_sh, v | (gb[wi + i + 1] << rsh), v)
            if i == 9:
                v = v & mask48
            if bsh == 0:
                mat[:, w0 + i] = v
            else:
                mat[:, w0 + i] |= v << bsh
                if i < 9 or bsh > 16:
                    mat[:, w0 + i + 1] |= v >> brsh

    mat[:, NW] = act_rhs.astype(np.uint64)
    return mat


def _z_vec_to_key(vec_v: np.ndarray, h_init: np.ndarray) -> np.ndarray:
    z = np.zeros(MT_N, dtype=np.uint32)
    v_bits = np.unpackbits(vec_v[:NW].view(np.uint8), bitorder="little")[:NV].reshape(32, MT_N)
    for b in range(32):
        z |= v_bits[b, ::-1].astype(np.uint32) << np.uint32(b)

    out_key = np.zeros(MT_N, dtype=np.uint32)
    for n in range(MT_N):
        xn = np.uint32(0)
        for d in (0, 227, 454, 623):
            if d > n:
                break
            zj = int(z[n - d])
            while zj:
                lsb = zj & -zj
                b = lsb.bit_length() - 1
                xn ^= h_init[b, d]
                zj ^= lsb
        out_key[n] = xn
    return out_key


def _sample_mt_tempered(init_key: np.ndarray, pos: np.ndarray) -> np.ndarray:
    raw = mt19937_raw_from_state(init_key, int(pos[-1]) + 1)
    return raw[pos]


def solve_mt_gf2_numpy(
    use: np.ndarray,
    *,
    stop: int = 128,
    max_bad: int = 16,
    block_splits: tuple[int, ...] = (9, 9, 9, 9, 9, 9, 10),
    chunk_rows: int = 1024,
) -> tuple[int, int, int, np.ndarray]:
    """Pure-NumPy vectorized uint64 M4RI GF(2) MT19937 solver with nullspace resolution."""
    use_arr = np.asarray(use, dtype=np.uint8).ravel()
    key = np.zeros(MT_N, dtype=np.uint32)
    act_pos = np.flatnonzero(use_arr)
    n_active = len(act_pos)
    if n_active == 0:
        return 0, 0, 0, key

    act_rhs = (use_arr[act_pos] == 2).astype(np.uint8)
    m_cap = NV + (64 if stop > 64 or stop <= 0 else stop)
    m_rows = min(n_active, m_cap)
    max_pos_needed = int(act_pos[m_rows - 1])

    g_arr, h_init = _compute_impulse_bitstreams(max_pos_needed + MT_N)
    mat = _build_gf2_matrix(g_arr, act_pos[:m_rows], act_rhs[:m_rows])
    del g_arr

    piv_col = np.empty(NV, dtype=np.int32)
    rank = 0
    one = np.uint64(1)
    t_buf = np.empty((1 << max(block_splits), W), dtype=np.uint64)

    for w0 in range(NW):
        if rank >= m_rows:
            break
        bit_pos = 0
        for k in block_splits:
            if rank >= m_rows:
                break
            mask_k_u64 = np.uint64((1 << k) - 1)
            shift = np.uint64(bit_pos)

            win = min(m_rows - rank, 64)
            col_slice = ((mat[rank : rank + win, w0] >> shift) & mask_k_u64).tolist()
            basis = [0] * k
            cnt = 0
            local_bits: list[int] = []
            piv_mask = 0

            for rel, x in enumerate(col_slice):
                while x:
                    lsb = x & -x
                    b = lsb.bit_length() - 1
                    if basis[b]:
                        x ^= basis[b]
                    else:
                        basis[b] = x
                        if rel != cnt:
                            ra, rb = rank + cnt, rank + rel
                            tmp = mat[ra, w0:].copy()
                            mat[ra, w0:] = mat[rb, w0:]
                            mat[rb, w0:] = tmp
                        local_bits.append(b)
                        piv_mask |= 1 << b
                        cnt += 1
                        break
                if cnt == k:
                    break

            if cnt < k and rank + win < m_rows:
                rest = ((mat[rank + win : m_rows, w0] >> shift) & mask_k_u64).tolist()
                for offset, x in enumerate(rest):
                    rel = win + offset
                    while x:
                        lsb = x & -x
                        b = lsb.bit_length() - 1
                        if basis[b]:
                            x ^= basis[b]
                        else:
                            basis[b] = x
                            ra, rb = rank + cnt, rank + rel
                            if ra != rb:
                                tmp = mat[ra, w0:].copy()
                                mat[ra, w0:] = mat[rb, w0:]
                                mat[rb, w0:] = tmp
                            local_bits.append(b)
                            piv_mask |= 1 << b
                            cnt += 1
                            break
                    if cnt == k:
                        break

            if cnt == 0:
                bit_pos += k
                continue

            piv_for_bit: list[np.ndarray | None] = [None] * k
            for i in range(cnt):
                ri = mat[rank + i, w0:]
                for prev in range(i):
                    if int(ri[0]) & (1 << (bit_pos + local_bits[prev])):
                        ri ^= mat[rank + prev, w0:]
                b_abs = bit_pos + local_bits[i]
                b_mask = 1 << b_abs
                for prev in range(i):
                    rp = mat[rank + prev, w0:]
                    if int(rp[0]) & b_mask:
                        rp ^= ri
                piv_col[rank + i] = w0 * 64 + b_abs
                piv_for_bit[local_bits[i]] = ri

            rank += cnt
            if rank >= m_rows:
                bit_pos += k
                continue

            rem_w = W - w0
            tbl = t_buf[: 1 << k, :rem_w]
            tbl[0] = 0
            for j in range(k):
                span = 1 << j
                p_row = piv_for_bit[j]
                if p_row is None:
                    tbl[span : 2 * span] = tbl[:span]
                else:
                    np.bitwise_xor(tbl[:span], p_row, out=tbl[span : 2 * span])

            pm_u64 = np.uint64(piv_mask)
            for r0 in range(rank, m_rows, chunk_rows):
                r1 = min(r0 + chunk_rows, m_rows)
                idx = ((mat[r0:r1, w0] >> shift) & pm_u64).astype(np.intp)
                mat[r0:r1, w0:] ^= tbl[idx]

            bit_pos += k

    del t_buf

    rem_rhs = (mat[rank:m_rows, NW] & one).astype(np.uint8)
    g_cnt = 0
    b_cnt = 0
    if stop > 0:
        for bit_val in rem_rhs:
            if bit_val:
                b_cnt += 1
            else:
                g_cnt += 1
            if g_cnt + b_cnt >= stop:
                break
            if max_bad > 0 and b_cnt >= max_bad:
                break

    vec_v = np.zeros(W, dtype=np.uint64)
    vec_v[NW] = one
    for r in range(rank - 1, -1, -1):
        c = int(piv_col[r])
        w0 = c >> 6
        acc = int(np.bitwise_xor.reduce(mat[r, w0:] & vec_v[w0:]))
        if acc.bit_count() & 1:
            vec_v[w0] |= one << np.uint64(c & 63)

    out_key = _z_vec_to_key(vec_v, h_init)

    full_rank = 19938 if use_arr[0] != 0 else 19937
    null_dim = full_rank - rank
    if b_cnt == 0 and 1 <= null_dim <= MAX_NULL_DIM and m_rows >= 19937:
        is_piv = np.zeros(NV, dtype=bool)
        is_piv[piv_col[:rank]] = True
        free_cols = np.flatnonzero(~is_piv)
        n_free = len(free_cols)
        if n_free <= 64:
            vn = np.zeros((n_free, NW), dtype=np.uint64)
            for j, fc in enumerate(free_cols):
                vn[j, int(fc) >> 6] = one << np.uint64(int(fc) & 63)
            for r in range(rank - 1, -1, -1):
                c = int(piv_col[r])
                w0 = c >> 6
                acc = np.bitwise_xor.reduce(vn[:, w0:] & mat[r, w0:NW], axis=1)
                acc ^= acc >> np.uint64(32)
                acc ^= acc >> np.uint64(16)
                acc ^= acc >> np.uint64(8)
                acc ^= acc >> np.uint64(4)
                acc ^= acc >> np.uint64(2)
                acc ^= acc >> np.uint64(1)
                vn[:, w0] |= (acc & one) << np.uint64(c & 63)

            deltas = []
            for j in range(n_free):
                dk = _z_vec_to_key(vn[j], h_init)
                if (int(dk[0]) & 0x80000000) != 0 or np.any(dk[1:] != 0):
                    deltas.append(dk)
                    if len(deltas) >= MAX_NULL_DIM:
                        break

            if deltas:
                ns = min(128, n_active)
                sample_pos = act_pos[:ns]
                base_t = _sample_mt_tempered(out_key, sample_pos)
                del_t = np.stack([_sample_mt_tempered(dk, sample_pos) for dk in deltas], axis=0)
                best_mask = 0
                best_score = -1
                for mask in range(1 << len(deltas)):
                    v = base_t.copy()
                    for i in range(len(deltas)):
                        if (mask >> i) & 1:
                            v ^= del_t[i]
                    centered = (v & np.uint32(0xFFFFFF)).astype(np.int64) - 0x800000
                    score = int(np.abs(centered).sum())
                    if score > best_score:
                        best_score = score
                        best_mask = mask
                for i in range(len(deltas)):
                    if (best_mask >> i) & 1:
                        out_key ^= deltas[i]

    del mat

    if use_arr[0] == 0:
        out_key[0] &= np.uint32(0x80000000)
    key[:] = out_key

    need_more = (g_cnt + b_cnt < stop) and not (max_bad > 0 and b_cnt >= max_bad)
    if need_more and m_rows < n_active and rank >= 19937 - MAX_NULL_DIM:
        raw = mt19937_raw_from_state(out_key, int(act_pos[-1]) + 1)
        rem_pos = act_pos[m_rows:]
        pred = ((raw[rem_pos] >> np.uint32(23)) & np.uint32(1)).astype(np.uint8)
        matches = pred == act_rhs[m_rows:]
        for ok in matches:
            if ok:
                g_cnt += 1
            else:
                b_cnt += 1
            if g_cnt + b_cnt >= stop:
                break
            if max_bad > 0 and b_cnt >= max_bad:
                break

    return rank, g_cnt, b_cnt, key


# ---------------------------------------------------------------------------
# Auto-compiled C99 accelerator loader (atomic cache + clean NumPy fallback)
# ---------------------------------------------------------------------------

def _load_c_solver() -> tuple[ctypes.CDLL | None, bool]:
    """Compile (once) and load bundled ``data/mt_gf2.c`` into a cached shared library."""
    global _C_SOLVER_LIB, _C_SOLVER_CHECKED, _C_SOLVER_PTHREADS
    with _C_SOLVER_LOCK:
        if _C_SOLVER_CHECKED:
            return _C_SOLVER_LIB, _C_SOLVER_PTHREADS
        _C_SOLVER_CHECKED = True

        src_path = Path(__file__).parent / "data" / "mt_gf2.c"
        if not src_path.is_file():
            return None, False

        cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
        if cc is None:
            return None, False

        src_hash = hashlib.sha256(src_path.read_bytes()).hexdigest()[:16]
        ext = ".dylib" if sys.platform == "darwin" else (".dll" if sys.platform == "win32" else ".so")

        def _usable_cache_dir(cand: Path) -> bool:
            try:
                cand.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=cand, prefix=".wmri_probe_", delete=True):
                    pass
                return True
            except OSError:
                return False

        env_dir = (os.environ.get("WEIGHT_MRI_CACHE_DIR") or "").strip()
        pref_dir = Path(env_dir) if env_dir else (Path.home() / ".cache" / "weight-mri")
        fallback_dir = Path(tempfile.gettempdir()) / "weight-mri-cache"
        if _usable_cache_dir(pref_dir):
            cache_dir = pref_dir
        elif _usable_cache_dir(fallback_dir):
            cache_dir = fallback_dir
        else:
            return None, False

        # Try pthreads-enabled build first on POSIX, then portable single-threaded C99
        variants: list[tuple[str, bool, list[str]]] = []
        if sys.platform != "win32":
            variants.append(
                (
                    f"libmt_gf2_{src_hash}_pt{ext}",
                    True,
                    [cc, "-std=c99", "-O3", "-DMT_GF2_USE_PTHREADS", "-pthread", "-shared", "-fPIC", str(src_path)],
                )
            )
        variants.append(
            (
                f"libmt_gf2_{src_hash}_st{ext}",
                False,
                [cc, "-std=c99", "-O3", "-shared", "-fPIC", str(src_path)],
            )
        )

        for fname, has_pt, cmd_base in variants:
            lib_path = cache_dir / fname
            # Attempt up to twice: if a pre-existing cached binary is corrupt or missing solve_ex,
            # unlink it and recompile once cleanly before moving on.
            for _attempt in range(2):
                compiled_fresh = False
                if not lib_path.is_file():
                    tmp_path = cache_dir / f".{fname}.{os.getpid()}.tmp"
                    try:
                        proc = subprocess.run(
                            cmd_base + ["-o", str(tmp_path)],
                            capture_output=True,
                            timeout=30,
                            check=False,
                        )
                        if proc.returncode != 0 or not tmp_path.is_file():
                            tmp_path.unlink(missing_ok=True)
                            break
                        os.replace(tmp_path, lib_path)
                        compiled_fresh = True
                    except Exception:
                        tmp_path.unlink(missing_ok=True)
                        break
                try:
                    lib = ctypes.CDLL(str(lib_path))
                    fn = lib.solve_ex
                    fn.argtypes = [
                        ctypes.c_char_p,
                        ctypes.c_long,
                        ctypes.POINTER(ctypes.c_long),
                        ctypes.POINTER(ctypes.c_long),
                        ctypes.c_int,
                        ctypes.c_int,
                        ctypes.c_int,
                        ctypes.c_void_p,
                    ]
                    fn.restype = ctypes.c_int
                    _C_SOLVER_LIB = lib
                    _C_SOLVER_PTHREADS = has_pt
                    return lib, has_pt
                except (OSError, AttributeError):
                    lib_path.unlink(missing_ok=True)
                    if compiled_fresh:
                        break
        return None, False


def solve_mt_gf2(
    use: np.ndarray,
    *,
    stop: int = 128,
    max_bad: int = 16,
    n_threads: int = 4,
    backend: str = "auto",
) -> tuple[int, int, int, np.ndarray, str]:
    """Solve MT19937 GF(2) state using C99 accelerator when available, or pure-NumPy M4RI fallback."""
    if int(n_threads) < 1:
        raise ValueError(f"n_threads must be >= 1 (got {n_threads})")
    use_u8 = np.ascontiguousarray(use, dtype=np.uint8).ravel()
    if backend not in ("auto", "c", "numpy"):
        raise ValueError(f"Unsupported GF(2) backend {backend!r}; choose 'auto', 'c', or 'numpy'.")

    if backend in ("auto", "c"):
        lib, has_pt = _load_c_solver()
        if lib is not None:
            good = ctypes.c_long(0)
            bad = ctypes.c_long(0)
            key = np.zeros(MT_N, dtype=np.uint32)
            rk = int(
                lib.solve_ex(
                    use_u8.tobytes(),
                    int(use_u8.size),
                    ctypes.byref(good),
                    ctypes.byref(bad),
                    int(stop),
                    int(max_bad),
                    int(max(1, n_threads)),
                    key.ctypes.data,
                )
            )
            if rk >= 0:
                bname = "c99_m4ri_pthreads" if (has_pt and n_threads > 1) else "c99_m4ri_1t"
                return rk, int(good.value), int(bad.value), key, bname
        if backend == "c":
            raise RuntimeError("Requested C99 GF(2) backend but no working C compiler/library is available.")

    rk, g_cnt, b_cnt, key = solve_mt_gf2_numpy(use_u8, stop=stop, max_bad=max_bad)
    return rk, g_cnt, b_cnt, key, "numpy_m4ri"


# ---------------------------------------------------------------------------
# Kurtosis, FFT seed scan, and PEFT draw-plan helpers
# ---------------------------------------------------------------------------

def _pearson_kurtosis(arr: np.ndarray) -> float:
    x = arr.ravel().astype(np.float64)
    if x.size < 16:
        return float("nan")
    x = x - x.mean()
    m2 = float(np.mean(x * x))
    if m2 <= 1e-30:
        return float("nan")
    m4 = float(np.mean((x * x) ** 2))
    return m4 / (m2 * m2)


def _analytic_haar_rotated_kurtosis(rank: int) -> float:
    """Expected Pearson kurtosis of a Haar-O(r) rotated Uniform(-b, b) matrix."""
    if rank <= 1:
        return 1.8
    return 3.0 - 3.6 / float(rank + 2)


def _select_reliable_signs(
    x_norm: np.ndarray,
    n_select: int = 21500,
    *,
    band_clip: bool = True,
) -> np.ndarray:
    """Select ``n_select`` highest-margin entries in ``[-1, 1]`` uniform units.

    When ``band_clip=True`` and heavy-tailed trained outliers exist (``p99 > 1.15``),
    excludes extreme outlier spikes (``|x| > 1.08 * scale``) and exact ``-1.0`` BF16
    wraparound artifacts so GF(2) pivots come from untouched uniform-edge entries.
    """
    a = np.abs(x_norm)
    valid = a > 0.0
    n_valid = int(valid.sum())
    if n_valid < n_select:
        return np.zeros(len(x_norm), dtype=np.uint8)

    if band_clip:
        a_v = a[valid]
        p99 = float(np.percentile(a_v, 99.0))
        if p99 > 1.15:
            # Estimate untouched uniform half-width from lower/mid quantile (robust to outliers)
            scale_est = float(np.median(a_v)) * 2.0
            cap = max(1.08, 1.08 * scale_est)
            cand = valid & (a <= cap)
            if int(cand.sum()) >= n_select + 512:
                valid = cand

    # Exclude exact -1.0 boundary (guards rare torch.set_default_dtype(bf16) half-open wrap)
    non_wrap = valid & ~(np.isclose(x_norm, -1.0, atol=1e-4))
    if int(non_wrap.sum()) >= n_select + 512:
        valid = non_wrap

    cand_idx = np.flatnonzero(valid)
    cand_a = a[cand_idx]
    if cand_a.size <= n_select:
        chosen = cand_idx
    else:
        part = np.argpartition(cand_a, -n_select)[-n_select:]
        chosen = cand_idx[part]

    use = np.zeros(len(x_norm), dtype=np.uint8)
    use[chosen] = np.where(x_norm[chosen] > 0.0, 2, 1).astype(np.uint8)
    return use


def _fft_seed_scan(
    first_a_flat: np.ndarray,
    predicted_offset: int,
    seeds: list[int],
    *,
    pad: int = 300,
    probe_len: int = 2048,
) -> tuple[int | None, int | None, float]:
    """Scan candidate integer seeds via FFT cross-correlation across ``±pad`` extra RNG draws."""
    n = min(probe_len, int(first_a_flat.size))
    if n < 64 or not seeds:
        return None, None, 0.0
    fft_n = 1 << (n + 2 * pad + 64).bit_length()
    q = first_a_flat[:n].astype(np.float64)
    q = q - q.mean()
    qn = float(np.linalg.norm(q))
    if qn <= 1e-12:
        return None, None, 0.0
    q = q / qn
    fq = np.conj(np.fft.rfft(q, fft_n))

    start_pos = max(0, predicted_offset - pad)
    eff_pad = predicted_offset - start_pos
    need_draws = start_pos + fft_n

    best_z = 0.0
    best_seed: int | None = None
    best_extra: int | None = None
    # For Uniform(-1, 1), std = 1/sqrt(3) -> sqrt(3) scales inner product with unit query to z-score
    scale_z = math.sqrt(3.0)

    for sd in seeds:
        raw = mt19937_raw_from_seed(sd, need_draws)
        w = uniform_m1_1_from_raw(raw[start_pos : start_pos + fft_n]).astype(np.float64)
        corr = np.fft.irfft(np.fft.rfft(w, fft_n) * fq, fft_n)[: 2 * pad + 1]
        # Maximize signed correlation so a negative lag spike can never mask a valid positive match!
        idx = int(np.argmax(corr))
        z = float(corr[idx]) * scale_z
        if z > best_z:
            best_z = z
            best_seed = int(sd)
            best_extra = int(idx - eff_pad)

    return best_seed, best_extra, best_z


@dataclass
class _PlannedModule:
    layer: int
    module: str
    a_key: str
    b_key: str
    rank: int
    in_dim: int
    out_dim: int
    has_lora_b_bias: bool
    stream_offset: int
    held_out: bool
    a_tensor: torch.Tensor | None = None
    b_tensor: torch.Tensor | None = None


def _build_peft_draw_plan(
    src: _LoraSource,
    *,
    adapter_name: str | None = None,
    max_layers: int = 8,
    target_pool_elems: int = 120_000,
) -> tuple[list[_PlannedModule], list[str], str | None]:
    """Build PEFT ``get_peft_model()`` MT19937 draw-offset plan from header metadata."""
    (
        _default_inv,
        _adapter_counts,
        default_adapter,
        _non_layer_keys,
        _vision_keys,
        _unrec_keys,
        _has_dora,
        inv_warnings,
        all_adapters_layer_inv,
        _aux_pairs,
    ) = _parse_peft_inventory(src.tensor_names)
    notes: list[str] = list(inv_warnings)

    if adapter_name is None:
        chosen_adapter = default_adapter
    else:
        chosen_adapter = adapter_name
        if chosen_adapter not in all_adapters_layer_inv:
            raise ValueError(
                f"Adapter namespace {chosen_adapter!r} not found (available: {sorted(all_adapters_layer_inv)})"
            )

    if chosen_adapter is None or chosen_adapter not in all_adapters_layer_inv:
        return [], notes + ["No PEFT layer LoRA tensors found in adapter safetensors header."], None

    by_layer: dict[int, dict[str, dict[str, str]]] = all_adapters_layer_inv[chosen_adapter]
    all_layers = sorted(by_layer.keys())
    if not all_layers:
        return [], notes + ["No numbered transformer layers found in PEFT adapter."], chosen_adapter

    mod_rank_order = {m: idx for idx, m in enumerate(_PEFT_MODULE_ORDER)}

    def _module_sort_key(mod_name: str) -> tuple[int, int, int, str]:
        # Natural numeric ordering for MoE experts (experts.2 before experts.10) + PEFT canonical order
        if mod_name.startswith("experts."):
            parts = mod_name.split(".")
            if len(parts) >= 3 and parts[1].isdigit():
                return (1, int(parts[1]), mod_rank_order.get(parts[2], 999), mod_name)
        if mod_name.startswith("shared_experts."):
            leaf = mod_name.split(".", 1)[1]
            return (2, 0, mod_rank_order.get(leaf, 999), mod_name)
        return (0, 0, mod_rank_order.get(mod_name, 999), mod_name)

    # Detect down_proj-only adapters so early layers feed GF(2) and only the final 1-2 layers are held out
    all_mod_names = {m for l_map in by_layer.values() for m in l_map.keys()}
    down_proj_only = (all_mod_names == {"down_proj"})

    plan: list[_PlannedModule] = []
    pos = 0
    pool_elems = 0
    layers_used = 0
    min_gf2_pool = 25_000

    for layer_pos_idx, layer_idx in enumerate(all_layers):
        mods_map = by_layer[layer_idx]
        ordered_mods = sorted(mods_map.keys(), key=_module_sort_key)
        layer_added = False
        for mod_name in ordered_mods:
            roles = mods_map[mod_name]
            a_key = roles.get("A")
            b_key = roles.get("B")
            if a_key is None or b_key is None:
                continue
            _, sh_a, _ = src.get_meta(a_key)
            _, sh_b, _ = src.get_meta(b_key)
            if len(sh_a) != 2 or len(sh_b) != 2:
                continue
            r, di = int(sh_a[0]), int(sh_a[1])
            do, r_b = int(sh_b[0]), int(sh_b[1])
            if r <= 0 or di <= 0 or do <= 0 or r != r_b:
                continue

            # PEFT lora_bias=True creates lora_B.bias, consuming +do RNG draws in nn.Linear.reset_parameters
            has_b_bias = "B_bias" in roles

            # Exact verified PEFT LoraLayer.update_layer() draw sequence:
            # 1. lora_A nn.Linear(di, r, bias=False) -> r*di draws
            # 2. lora_B nn.Linear(r, do, bias=has_b_bias) -> r*do (+ do if bias) draws
            # 3. reset_lora_parameters() kaiming_uniform_(lora_A) -> r*di draws [A_0 lives here]
            pos += r * di + r * do + (do if has_b_bias else 0)
            if down_proj_only:
                # Hold out only once pool has enough elements for GF(2) (and at least 1 trailing layer remains)
                held_out = (pool_elems >= min_gf2_pool) or (layer_pos_idx == len(all_layers) - 1 and len(all_layers) > 1)
            else:
                held_out = mod_name == "down_proj"
            plan.append(
                _PlannedModule(
                    layer=layer_idx,
                    module=mod_name,
                    a_key=a_key,
                    b_key=b_key,
                    rank=r,
                    in_dim=di,
                    out_dim=do,
                    has_lora_b_bias=has_b_bias,
                    stream_offset=pos,
                    held_out=held_out,
                )
            )
            pos += r * di
            if not held_out:
                pool_elems += r * di
            layer_added = True

        if layer_added:
            layers_used += 1
            have_heldout = any(pm.held_out for pm in plan)
            # Extend beyond max_layers when needed to reach min_gf2_pool (e.g., r=4 single-module adapters)
            if pool_elems >= min_gf2_pool and (
                (layers_used >= max_layers and (have_heldout or not down_proj_only))
                or (layers_used >= 2 and pool_elems >= target_pool_elems and (have_heldout or not down_proj_only))
            ):
                break

    return plan, notes, chosen_adapter


# ---------------------------------------------------------------------------
# Layer-0 whitened input decoding (CPU-only, chunked, 128-trial Haar null)
# ---------------------------------------------------------------------------

def _decode_layer0_inputs(
    base_model: str,
    l0_pairs: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor | None]],
    *,
    base_revision: str = "main",
    top_k: int = 25,
    null_trials: int = 128,
    chunk_rows: int = 4096,
) -> RewindInputDecodeResult:
    """Decode Layer-0 raw ``A`` vs. rewound ``dA = A - c*A_0`` in whitened base embedding space.

    Runs strictly on CPU in 4,096-row chunks (avoiding MPS memory limits) and calibrates
    ``rewound_max_z`` against an exact joint full-rank Haar-random orthogonal-rotation null
    preserving both each module's singular spectrum and cross-module Layer-0 correlations.
    """
    if int(null_trials) < 16:
        raise ValueError(f"null_trials must be >= 16 (got {null_trials})")
    if int(top_k) < 0:
        raise ValueError(f"top_k must be >= 0 (got {top_k})")

    b_src = _ArchSource(base_model, revision=base_revision)
    if b_src.kind in ("hf_gguf", "local_gguf"):
        raise ValueError("rewind-hf --decode-input requires a safetensors base model.")

    embed_key = "model.embed_tokens.weight"
    if b_src.is_tensor_mlx(embed_key) or b_src.is_tensor_awq(embed_key):
        raise ValueError("rewind-hf --decode-input requires an unquantized float base embed_tokens tensor.")

    e_meta = b_src.get_tensor_meta(embed_key)
    if e_meta is None or len(e_meta[1]) != 2:
        raise ValueError(f"Could not locate 2D {embed_key!r} in base model {base_model!r}.")
    vocab_n, hidden_d = int(e_meta[1][0]), int(e_meta[1][1])

    need_attn = any(m.rsplit(".", 1)[-1] in _L0_ATTN_IN_MODS for m, _, _, _ in l0_pairs)
    need_mlp = any(m.rsplit(".", 1)[-1] in _L0_MLP_IN_MODS for m, _, _, _ in l0_pairs)

    attn_norm_key = "model.layers.0.input_layernorm.weight"
    # Prefer Gemma-2/3/4 pre_feedforward_layernorm over post_attention_layernorm when present!
    mlp_norm_key = (
        "model.layers.0.pre_feedforward_layernorm.weight"
        if b_src.resolve_key("model.layers.0.pre_feedforward_layernorm.weight") is not None
        else "model.layers.0.post_attention_layernorm.weight"
    )
    norm_keys: list[str] = []
    if need_attn:
        norm_keys.append(attn_norm_key)
    if need_mlp:
        norm_keys.append(mlp_norm_key)

    norm_tensors, mb_norms = b_src.load_tensors(norm_keys)
    gemma_offset = _is_gemma_rmsnorm(b_src.config)
    total_mb = mb_norms

    vocab = load_vocab_lookup(base_model, revision=b_src.resolved_commit or base_revision, index=b_src.remote_idx)
    id_to_tok = {int(tid): tok for tok, tid in vocab.items()}

    norm_gammas: dict[str, np.ndarray] = {}
    for nk in norm_keys:
        if nk in norm_tensors:
            g = norm_tensors[nk].detach().cpu().float().numpy()
            if not np.isfinite(g).all():
                raise ValueError(f"Base model Layer-0 norm {nk!r} contains non-finite weights.")
            if gemma_offset:
                g = g + 1.0
            norm_gammas[nk] = g.astype(np.float64)

    if not norm_gammas:
        raise ValueError(f"Base model {base_model!r} is missing Layer-0 RMSNorm weights ({norm_keys}).")

    e_chunks: list[np.ndarray] = []
    row_norms = np.zeros(vocab_n, dtype=np.float64)

    for s in range(0, vocab_n, chunk_rows):
        take = min(chunk_rows, vocab_n - s)
        raw, dt, sh, mb_c = b_src.load_slice_raw(embed_key, max_rows=take, row_offset=s)
        total_mb += mb_c
        u16: np.ndarray | None = None
        if dt == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2").reshape(sh)
            ec = (u16.astype(np.uint32) << 16).view(np.float32)
        elif dt == "F16":
            ec = np.frombuffer(raw, dtype="<f2").reshape(sh).astype(np.float32)
        elif dt == "F32":
            ec = np.frombuffer(raw, dtype="<f4").reshape(sh).copy()
        else:
            from .remote import decode_safetensors_tensor
            ec = decode_safetensors_tensor(raw, dt, sh).float().numpy()
        if not np.isfinite(ec).all():
            raise ValueError(f"Base model {embed_key!r} contains non-finite weights.")
        row_norms[s : s + take] = np.linalg.norm(ec.astype(np.float64), axis=1)
        if u16 is not None:
            e_chunks.append(u16.copy())
        elif ec.size == 0 or float(np.max(np.abs(ec))) <= 32768.0:
            e_chunks.append(ec.astype(np.float16))
        else:
            # Avoid float16 overflow (> 65504) on large-magnitude F32 embeddings
            e_chunks.append(ec.astype(np.float32))

    med_rn = float(np.median(row_norms[row_norms > 0])) if np.any(row_norms > 0) else 1.0
    dead_mask = row_norms < (0.1 * med_rn)
    n_live = int((~dead_mask).sum())
    if n_live < 64:
        raise ValueError("Base model embed_tokens has too few non-zero rows for Layer-0 whitening.")

    def _chunk_f32(idx: int) -> np.ndarray:
        arr = e_chunks[idx]
        if arr.dtype == np.uint16:
            return (arr.astype(np.uint32) << 16).view(np.float32)
        return arr.astype(np.float32, copy=False)

    whiteners: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for nk, gamma in norm_gammas.items():
        sum_x = np.zeros(hidden_d, dtype=np.float64)
        sum_xx = np.zeros((hidden_d, hidden_d), dtype=np.float64)
        for ci, s in enumerate(range(0, vocab_n, chunk_rows)):
            ec = _chunk_f32(ci).astype(np.float64)
            live_sl = ~dead_mask[s : s + ec.shape[0]]
            if not live_sl.any():
                continue
            el = ec[live_sl]
            rms = np.sqrt(np.maximum(np.mean(el * el, axis=1, keepdims=True), 1e-12))
            x = (el / rms) * gamma[None, :]
            sum_x += x.sum(axis=0)
            sum_xx += x.T @ x
        mu = sum_x / float(n_live)
        cov = (sum_xx / float(n_live)) - np.outer(mu, mu)
        cov = 0.5 * (cov + cov.T)
        evals, evecs = np.linalg.eigh(cov)
        evals = np.maximum(evals, 0.0)
        reg = 0.05 * float(np.mean(evals))
        inv_sqrt = (evals + max(reg, 1e-12)) ** -0.5
        w_mat = (evecs * inv_sqrt[None, :]) @ evecs.T
        whiteners[nk] = (mu.astype(np.float32), w_mat.astype(np.float32))

    raw_scores_list: list[np.ndarray] = []
    rew_scores_list: list[np.ndarray] = []
    b_rew_scores_list: list[np.ndarray] = []
    used_mods: list[str] = []

    by_norm: dict[str, list[tuple[str, np.ndarray, np.ndarray, np.ndarray | None]]] = {}
    all_da_ordered: list[tuple[str, int, np.ndarray]] = []
    for mod_name, a_t, da_t, b_t in l0_pairs:
        nk = attn_norm_key if mod_name.rsplit(".", 1)[-1] in _L0_ATTN_IN_MODS else mlp_norm_key
        if nk not in whiteners or a_t.shape[1] != hidden_d:
            continue
        a_np = a_t.detach().cpu().float().numpy()
        da_np = da_t.detach().cpu().float().numpy()
        b_da_np: np.ndarray | None = None
        if b_t is not None:
            b_np = b_t.detach().cpu().float().numpy()
            if float(np.linalg.norm(b_np)) > 1e-12:
                _, r_b = np.linalg.qr(b_np, mode="reduced")
                b_da_np = (r_b @ da_np).astype(np.float32)
        mi_in_norm = len(by_norm.get(nk, []))
        by_norm.setdefault(nk, []).append((mod_name, a_np, da_np, b_da_np))
        all_da_ordered.append((nk, mi_in_norm, da_np))
        used_mods.append(mod_name)

    if not used_mods:
        raise ValueError("No Layer-0 input modules (q/k/v/gate/up) match base hidden_dim.")

    # Joint full-rank Haar-random orthogonal-rotation null across ALL Layer-0 modules:
    # 1. Stack every module's dA (row-normalized to match scale invariance; real scores are MAD-invariant)
    #    and take exact economy SVD M_stack = U @ diag(S) @ Vt to obtain a SINGLE shared orthonormal right
    #    basis V_shared (preserving exact inter-module correlations AND every module's full singular spectrum).
    # 2. For each trial t, draw ONE exact Haar-orthonormal matrix Q_t in R^{D x K_eff} via QR with positive
    #    diag(R) sign correction (never mutating columns before orthogonalization!), so rotated modules
    #    dA_m^(t) = C_m @ Q_t^T share the exact joint correlation structure of real Layer-0 dA matrices.
    m_stack = np.vstack([
        da_np.astype(np.float64) / max(float(np.linalg.norm(da_np.astype(np.float64))), 1e-12)
        for _, _, da_np in all_da_ordered
    ])
    _, s_joint, vt_joint = np.linalg.svd(m_stack, full_matrices=False)
    nz_s = s_joint > (1e-10 * float(s_joint[0])) if s_joint.size > 0 and s_joint[0] > 0.0 else np.zeros(0, dtype=bool)
    k_full = int(nz_s.sum())
    # Cap K_eff at 96 for memory/speed on very high-rank (r=64+) multi-module stacks while preserving
    # exact isotropic residual tail energy outside K_eff so MAD is NEVER deflated!
    k_eff = min(max(k_full, 1), hidden_d, 96)
    v_shared = vt_joint[:k_eff]  # (k_eff, hidden_d), orthonormal rows

    # Precompute exact module coefficients C_m (r_m, k_eff) and residual isotropic tail variance
    c_mats_by_norm: dict[str, list[tuple[np.ndarray, float]]] = {}
    for nk, _, da_np in all_da_ordered:
        da64 = da_np.astype(np.float64)
        c_m = da64 @ v_shared.T  # (r_m, k_eff)
        resid = da64 - c_m @ v_shared
        tail_var = float(np.sum(resid * resid)) / float(hidden_d)
        c_mats_by_norm.setdefault(nk, []).append((c_m.astype(np.float32), tail_var))

    # Pre-generate `null_trials` exact Haar-orthonormal frames Q_t in R^{D x k_eff} (shared across norms!)
    rng = np.random.default_rng(20260800)
    q_trials = np.empty((null_trials, hidden_d, k_eff), dtype=np.float32)
    for ti in range(null_trials):
        g_t = rng.standard_normal((hidden_d, k_eff))
        q_t, r_t = np.linalg.qr(g_t, mode="reduced")
        diag_sign = np.sign(np.diag(r_t))
        diag_sign[diag_sign == 0.0] = 1.0
        q_trials[ti] = (q_t * diag_sign[None, :]).astype(np.float32)

    null_acc = np.zeros((vocab_n, null_trials), dtype=np.float32)
    n_mods_total = len(used_mods)

    for nk, items in by_norm.items():
        mu, w_mat = whiteners[nk]
        gamma = norm_gammas[nk].astype(np.float32)
        n_m = len(items)
        mod_raw = [np.zeros(vocab_n, dtype=np.float32) for _ in range(n_m)]
        mod_rew = [np.zeros(vocab_n, dtype=np.float32) for _ in range(n_m)]
        mod_brew = [np.zeros(vocab_n, dtype=np.float32) if it[3] is not None else None for it in items]
        mod_null = [np.zeros((vocab_n, null_trials), dtype=np.float32) for _ in range(n_m)]
        c_list = c_mats_by_norm[nk]

        # Batch trials in groups so (chunk, D) @ (D, B*k_eff) stays L3-cache friendly
        trial_batch = max(1, min(null_trials, max(1, 512 // max(1, k_eff))))

        for ci, s in enumerate(range(0, vocab_n, chunk_rows)):
            ec = _chunk_f32(ci)
            e = s + ec.shape[0]
            rms = np.sqrt(np.maximum(np.mean(ec * ec, axis=1, keepdims=True), 1e-12))
            x = (ec / rms) * gamma[None, :]
            z = (x - mu[None, :]) @ w_mat
            zn = np.linalg.norm(z, axis=1, keepdims=True)
            z = z / np.maximum(zn, 1e-6)

            for mi, (_, a_np, da_np, b_da_np) in enumerate(items):
                mod_raw[mi][s:e] = np.linalg.norm(z @ a_np.T, axis=1)
                mod_rew[mi][s:e] = np.linalg.norm(z @ da_np.T, axis=1)
                if b_da_np is not None and mod_brew[mi] is not None:
                    mod_brew[mi][s:e] = np.linalg.norm(z @ b_da_np.T, axis=1)  # type: ignore[index]

            # Project Z once per trial batch through the shared Haar frames Q_t, then apply each module's C_m^T
            for tb0 in range(0, null_trials, trial_batch):
                tb1 = min(tb0 + trial_batch, null_trials)
                bsz = tb1 - tb0
                q_blk = np.transpose(q_trials[tb0:tb1], (1, 0, 2)).reshape(hidden_d, bsz * k_eff)
                zp = (z @ q_blk).reshape(e - s, bsz, k_eff)
                for mi, (c_m, tail_var) in enumerate(c_list):
                    # (chunk, bsz, k_eff) @ (k_eff, r_m) -> (chunk, bsz, r_m)
                    proj_m = np.einsum("nbk,rk->nbr", zp, c_m, optimize=True)
                    sq_n = np.sum(proj_m * proj_m, axis=2)
                    if tail_var > 0.0:
                        sq_n = sq_n + np.float32(tail_var)
                    mod_null[mi][s:e, tb0:tb1] = np.sqrt(np.maximum(sq_n, np.float32(0.0)))

        def _mad_z(vec: np.ndarray) -> np.ndarray:
            lv = vec[~dead_mask]
            med = float(np.median(lv))
            mad = float(np.median(np.abs(lv - med))) * 1.4826
            return (vec - med) / max(mad, 1e-9)

        for mi in range(n_m):
            raw_scores_list.append(_mad_z(mod_raw[mi]))
            rew_scores_list.append(_mad_z(mod_rew[mi]))
            if mod_brew[mi] is not None:
                b_rew_scores_list.append(_mad_z(mod_brew[mi]))  # type: ignore[arg-type]
            nl = mod_null[mi]
            lv_n = nl[~dead_mask]
            med_n = np.median(lv_n, axis=0, keepdims=True)
            mad_n = np.median(np.abs(lv_n - med_n), axis=0, keepdims=True) * 1.4826
            null_acc += (nl - med_n) / np.maximum(mad_n, 1e-9)

    raw_z = np.mean(np.stack(raw_scores_list, axis=0), axis=0)
    rew_z = np.mean(np.stack(rew_scores_list, axis=0), axis=0)
    raw_z[dead_mask] = -99.0
    rew_z[dead_mask] = -99.0

    null_z = null_acc / float(n_mods_total)
    null_z[dead_mask, :] = -99.0
    null_maxes = np.max(null_z, axis=0)
    null_p95 = float(np.percentile(null_maxes, 95.0))
    null_p99 = float(np.percentile(null_maxes, 99.0))

    raw_max = float(np.max(raw_z))
    rew_max = float(np.max(rew_z))
    gain = rew_max / max(raw_max, 1e-6)

    eff_top_k = max(0, int(top_k))

    def _top_list(scores: np.ndarray) -> list[dict[str, Any]]:
        if eff_top_k <= 0:
            return []
        out: list[dict[str, Any]] = []
        for tid in np.argsort(scores)[::-1]:
            tid_i = int(tid)
            if dead_mask[tid_i]:
                continue
            raw_t = id_to_tok.get(tid_i)
            lbl = _decode_vocab_token(raw_t) if raw_t is not None else f"<id:{tid_i}>"
            if id_to_tok and not _is_readable_vocab_token(lbl) and not (lbl.startswith("<") and lbl.endswith(">")):
                continue
            out.append({"token_id": tid_i, "token": lbl, "z": round(float(scores[tid_i]), 2)})
            if len(out) >= eff_top_k:
                break
        return out

    delta_top: list[dict[str, Any]] = []
    if b_rew_scores_list:
        brew_z = np.mean(np.stack(b_rew_scores_list, axis=0), axis=0)
        brew_z[dead_mask] = -99.0
        delta_top = _top_list(brew_z)

    notes = [
        "Rewound Layer-0 tokens reflect training-input vocabulary (user prompts, system prompts, triggers, and assistant outputs fed back during autoregressive SFT) — not guaranteed user-side triggers.",
    ]
    if rew_max <= null_p95:
        notes.append(
            f"Rewound max z ({rew_max:.2f}) did not exceed the {null_trials}-trial joint Haar-rotation null p95 ({null_p95:.2f}); "
            "Layer-0 input signal is not statistically above chance (e.g., MLP-only or high-drift adapter)."
        )

    return RewindInputDecodeResult(
        base_model=base_model,
        base_commit=b_src.resolved_commit,
        modules_used=used_mods,
        vocab_size=vocab_n,
        raw_max_z=round(raw_max, 2),
        rewound_max_z=round(rew_max, 2),
        z_gain_ratio=round(gain, 2),
        null_trials=int(null_trials),
        null_max_z_p95=round(null_p95, 2),
        null_max_z_p99=round(null_p99, 2),
        signal_significant=bool(rew_max > null_p95),
        raw_top_tokens=_top_list(raw_z),
        rewound_top_tokens=_top_list(rew_z),
        delta_top_tokens=delta_top,
        streamed_base_mb=round(total_mb, 2),
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Main public entry points: rewind_hf and verify_merged_birth_cert
# ---------------------------------------------------------------------------

def rewind_hf(
    target: str,
    *,
    revision: str = "main",
    prefix: str = "",
    adapter_name: str | None = None,
    seeds: list[int] | None = None,
    verify_seed: int | None = None,
    allow_gf2: bool = True,
    backend: str = "auto",
    n_threads: int = 4,
    decode_input: bool = False,
    base_model: str | None = None,
    base_revision: str = "main",
    top_k: int = 25,
    null_trials: int = 128,
    _out_l0_rewound: dict[str, torch.Tensor] | None = None,
) -> RewindReport:
    """Recover the exact MT19937 initialization ``A_0`` of a local or HF PEFT LoRA adapter.

    Streams only the early layers (typically ~2–10 MB) needed for seed scan / GF(2) state
    recovery and held-out verification, plus optional base ``embed_tokens`` + Layer-0 norms
    when ``decode_input=True``.
    """
    t0 = time.time()
    if int(n_threads) < 1:
        raise ValueError(f"n_threads must be >= 1 (got {n_threads})")
    if int(top_k) < 0:
        raise ValueError(f"top_k must be >= 0 (got {top_k})")
    if decode_input and int(null_trials) < 16:
        raise ValueError(f"null_trials must be >= 16 (got {null_trials})")

    src = _LoraSource(target, revision=revision, prefix=prefix)
    notes: list[str] = list(src.warnings)
    issue_tags: list[str] = []

    # When adapter_config.json is present and omits init_lora_weights, PEFT defaults to True (Kaiming Uniform).
    if not src.has_config:
        init_decl: Any = "unknown"
    elif "init_lora_weights" in src.config and src.config["init_lora_weights"] is None:
        init_decl = "unknown"
    else:
        init_decl = src.config.get("init_lora_weights", True)
    _, _, _, _, _, cfg_base = _validate_adapter_config(src.config)

    plan, plan_notes, chosen_adapter = _build_peft_draw_plan(src, adapter_name=adapter_name)
    notes.extend(plan_notes)
    base_cov = {
        "adapter_name": chosen_adapter,
        "has_config": src.has_config,
        "allow_gf2": allow_gf2,
        "decode_input": decode_input,
    }

    if not plan:
        return RewindReport(
            target=target,
            verdict="INSUFFICIENT_TENSORS",
            method=None,
            solver_backend=None,
            init_lora_weights_declared=init_decl,
            recovered_seed=None,
            extra_draws=None,
            state_sha256=None,
            gf2_rank=None,
            gf2_consistent=None,
            gf2_inconsistent=None,
            mean_rho=None,
            heldout_rho=None,
            median_scale_c=None,
            median_drift_ratio=None,
            min_kurtosis=None,
            median_kurtosis=None,
            max_kurtosis=None,
            median_std_ratio=None,
            expected_rotated_kurtosis=None,
            n_modules_sampled=0,
            n_elements_pooled=0,
            verified_seed=verify_seed,
            verify_seed_match=False if verify_seed is not None else None,
            issue_tags=["NO_LORA_LAYER_TENSORS"],
            notes=notes,
            resolved_commit=src.resolved_commit,
            elapsed_sec=round(time.time() - t0, 2),
            coverage=base_cov,
        )

    # Stream planned lora_A tensors (plus Layer-0 lora_B if decode_input is requested)
    keys_to_load: list[str] = [pm.a_key for pm in plan]
    if decode_input:
        for pm in plan:
            pm_leaf = pm.module.rsplit(".", 1)[-1]
            if pm.layer == 0 and (pm_leaf in _L0_ATTN_IN_MODS or pm_leaf in _L0_MLP_IN_MODS):
                keys_to_load.append(pm.b_key)
    loaded, mb_adapter = src.fetch_tensors(list(dict.fromkeys(keys_to_load)))

    kurt_vals: list[float] = []
    std_ratios: list[float] = []
    ranks_seen: list[int] = []
    dead_count = 0
    non_finite = False

    for pm in plan:
        a_t = loaded.get(pm.a_key)
        if a_t is None:
            continue
        if not bool(torch.isfinite(a_t).all().item()):
            non_finite = True
            break
        pm.a_tensor = a_t.float()
        if pm.b_key in loaded:
            b_t = loaded[pm.b_key]
            if not bool(torch.isfinite(b_t).all().item()):
                non_finite = True
                break
            pm.b_tensor = b_t.float()
        a_np = pm.a_tensor.numpy()
        if float(np.linalg.norm(a_np)) <= 1e-12:
            dead_count += 1
            continue
        k_val = _pearson_kurtosis(a_np)
        if math.isfinite(k_val):
            kurt_vals.append(k_val)
        expected_std = 1.0 / math.sqrt(3.0 * float(pm.in_dim))
        std_ratios.append(float(np.std(a_np)) / expected_std)
        ranks_seen.append(pm.rank)

    if non_finite:
        return RewindReport(
            target=target,
            verdict="NON_FINITE_WEIGHTS",
            method=None,
            solver_backend=None,
            init_lora_weights_declared=init_decl,
            recovered_seed=None,
            extra_draws=None,
            state_sha256=None,
            gf2_rank=None,
            gf2_consistent=None,
            gf2_inconsistent=None,
            mean_rho=None,
            heldout_rho=None,
            median_scale_c=None,
            median_drift_ratio=None,
            min_kurtosis=None,
            median_kurtosis=None,
            max_kurtosis=None,
            median_std_ratio=None,
            expected_rotated_kurtosis=None,
            n_modules_sampled=len(plan),
            n_elements_pooled=0,
            verified_seed=verify_seed,
            verify_seed_match=False if verify_seed is not None else None,
            issue_tags=["NON_FINITE_WEIGHTS"],
            notes=notes,
            resolved_commit=src.resolved_commit,
            elapsed_sec=round(time.time() - t0, 2),
            streamed_mb=round(mb_adapter, 3),
            coverage=base_cov,
        )

    plan_loaded = [pm for pm in plan if pm.a_tensor is not None]
    if not plan_loaded or dead_count == len(plan_loaded):
        return RewindReport(
            target=target,
            verdict="DEAD_ADAPTER",
            method=None,
            solver_backend=None,
            init_lora_weights_declared=init_decl,
            recovered_seed=None,
            extra_draws=None,
            state_sha256=None,
            gf2_rank=None,
            gf2_consistent=None,
            gf2_inconsistent=None,
            mean_rho=None,
            heldout_rho=None,
            median_scale_c=None,
            median_drift_ratio=None,
            min_kurtosis=None,
            median_kurtosis=None,
            max_kurtosis=None,
            median_std_ratio=None,
            expected_rotated_kurtosis=None,
            n_modules_sampled=len(plan_loaded),
            n_elements_pooled=0,
            verified_seed=verify_seed,
            verify_seed_match=False if verify_seed is not None else None,
            issue_tags=["ALL_ZERO_LORA_A"],
            notes=notes,
            resolved_commit=src.resolved_commit,
            elapsed_sec=round(time.time() - t0, 2),
            streamed_mb=round(mb_adapter, 3),
            coverage=base_cov,
        )

    min_k = round(float(min(kurt_vals)), 4) if kurt_vals else None
    med_k = round(float(np.median(kurt_vals)), 4) if kurt_vals else None
    max_k = round(float(max(kurt_vals)), 4) if kurt_vals else None
    med_sr = round(float(np.median(std_ratios)), 4) if std_ratios else None
    med_r = int(np.median(ranks_seen)) if ranks_seen else 0
    exp_rot_k = round(_analytic_haar_rotated_kurtosis(med_r), 4) if med_r > 0 else None

    pool_elems = sum(pm.rank * pm.in_dim for pm in plan_loaded if not pm.held_out)

    # Check declared non-Kaiming initialization (e.g. gaussian, pissa, olora, loftq, False)
    is_declared_uniform = (init_decl is True) or (isinstance(init_decl, str) and init_decl.lower() in ("true", "default"))
    if src.has_config and init_decl not in (True, "unknown", None) and not is_declared_uniform:
        notes.append(
            f"adapter_config.json declares init_lora_weights={init_decl!r}; MT19937 Kaiming-Uniform rewinding applies only to default Kaiming-Uniform adapters."
        )
        return RewindReport(
            target=target,
            verdict="UNSUPPORTED_INIT",
            method=None,
            solver_backend=None,
            init_lora_weights_declared=init_decl,
            recovered_seed=None,
            extra_draws=None,
            state_sha256=None,
            gf2_rank=None,
            gf2_consistent=None,
            gf2_inconsistent=None,
            mean_rho=None,
            heldout_rho=None,
            median_scale_c=None,
            median_drift_ratio=None,
            min_kurtosis=min_k,
            median_kurtosis=med_k,
            max_kurtosis=max_k,
            median_std_ratio=med_sr,
            expected_rotated_kurtosis=exp_rot_k,
            n_modules_sampled=len(plan_loaded),
            n_elements_pooled=pool_elems,
            verified_seed=verify_seed,
            verify_seed_match=False if verify_seed is not None else None,
            notes=notes,
            resolved_commit=src.resolved_commit,
            elapsed_sec=round(time.time() - t0, 2),
            streamed_mb=round(mb_adapter, 3),
            coverage=base_cov,
        )

    # Pick the first non-dead module (preferring >= 256 elements) as FFT probe module so a zeroed L0.q_proj
    # never blinds seed scan or --verify-seed!
    first_pm = plan_loaded[0]
    probe_pm = first_pm
    for pm_c in plan_loaded:
        arr_c = pm_c.a_tensor.numpy()  # type: ignore[union-attr]
        if float(np.linalg.norm(arr_c)) > 1e-12 and arr_c.size >= 256:
            probe_pm = pm_c
            break
    else:
        for pm_c in plan_loaded:
            if float(np.linalg.norm(pm_c.a_tensor.numpy())) > 1e-12:  # type: ignore[union-attr]
                probe_pm = pm_c
                break
    probe_a_np = probe_pm.a_tensor.numpy().ravel()  # type: ignore[union-attr]

    def _verify_seed_multi_module(sd_cand: int, ex_cand: int) -> tuple[bool, float, float | None, np.ndarray | None]:
        """Verify candidate (seed, extra_draws) across ALL live sampled + held-out modules."""
        if first_pm.stream_offset + ex_cand < 0:
            return False, 0.0, None, None
        max_end = max(pm.stream_offset + pm.rank * pm.in_dim for pm in plan_loaded) + max(0, ex_cand) + 64
        raw_cand = mt19937_raw_from_seed(sd_cand, max_end)
        all_r: list[float] = []
        held_r: list[float] = []
        for pm in plan_loaded[: min(len(plan_loaded), 14)]:
            off = pm.stream_offset + ex_cand
            sz = pm.rank * pm.in_dim
            if off < 0 or off + sz > raw_cand.size:
                continue
            am = pm.a_tensor.numpy().ravel()  # type: ignore[union-attr]
            am_n = float(np.linalg.norm(am))
            if am_n <= 1e-12:
                continue
            a0_m = kaiming_uniform_from_raw(raw_cand[off : off + sz], pm.in_dim)
            a0_n = float(np.linalg.norm(a0_m))
            if a0_n > 1e-12:
                rv = float(np.dot(am, a0_m) / (am_n * a0_n))
                all_r.append(rv)
                if pm.held_out:
                    held_r.append(rv)
        if not all_r:
            return False, 0.0, None, None
        m_rho = float(np.mean(all_r))
        h_rho = float(np.mean(held_r)) if held_r else None
        ok_h = (h_rho is None) or (h_rho >= 0.35)
        return bool(m_rho >= 0.45 and ok_h), m_rho, h_rho, raw_cand

    # Stage 0: Optional explicit --verify-seed check (multi-module verified against spoofing!)
    verify_match: bool | None = None
    verify_rho: float | None = None
    verify_z: float | None = None

    if verify_seed is not None:
        verify_match = False
        verify_rho = 0.0
        sd_v, ex_v, z_v = _fft_seed_scan(probe_a_np, probe_pm.stream_offset, [int(verify_seed)])
        verify_z = round(float(z_v), 2)
        if sd_v is not None and ex_v is not None and z_v >= 10.0:
            ok_v, m_rho_v, _, _ = _verify_seed_multi_module(sd_v, ex_v)
            verify_rho = round(m_rho_v, 5)
            verify_match = bool(ok_v)

    # Stage 1: Fast FFT seed scan
    cand_seeds = list(dict.fromkeys(([int(verify_seed)] if verify_seed is not None else []) + (list(seeds) if seeds is not None else list(_DEFAULT_SEEDS))))
    recovered_seed: int | None = None
    extra_draws: int | None = None
    recovered_stream_raw: np.ndarray | None = None
    stream_base_offset = first_pm.stream_offset
    method: str | None = None
    solver_backend: str | None = None
    state_sha256: str | None = None
    gf2_rank: int | None = None
    gf2_good: int | None = None
    gf2_bad: int | None = None

    sd_hit, ex_hit, z_hit = _fft_seed_scan(probe_a_np, probe_pm.stream_offset, cand_seeds)
    if sd_hit is not None and ex_hit is not None and z_hit >= 10.0:
        ok_hit, _, _, raw_cand = _verify_seed_multi_module(sd_hit, ex_hit)
        if ok_hit and raw_cand is not None:
            recovered_seed = sd_hit
            extra_draws = ex_hit
            stream_base_offset = 0
            recovered_stream_raw = raw_cand
            method = "seed_scan"
            solver_backend = "fft_seed_scan"

    # Stage 2: Unknown-seed GF(2) MT19937 state recovery
    if recovered_stream_raw is None and allow_gf2 and pool_elems >= 21_500:
        st_off = first_pm.stream_offset
        last_end = max(pm.stream_offset + pm.rank * pm.in_dim for pm in plan_loaded)
        x_buf = np.zeros(last_end - st_off, dtype=np.float32)
        for pm in plan_loaded:
            if pm.held_out:
                continue
            rel = pm.stream_offset - st_off
            sz = pm.rank * pm.in_dim
            x_buf[rel : rel + sz] = (pm.a_tensor.numpy().ravel() * math.sqrt(float(pm.in_dim))).astype(np.float32)  # type: ignore[union-attr]

        # Attempt 1: band-clipped high-margin selection (protects against heavy-tailed trained spikes)
        # Attempt 2 (only if Attempt 1 fails with bad > 0): unclipped top-21500 fallback
        for attempt_idx, band_clip in enumerate((True, False)):
            use = _select_reliable_signs(x_buf, n_select=21500, band_clip=band_clip)
            if int(np.count_nonzero(use)) < 20_500:
                continue
            rk, g_cnt, b_cnt, key_u32, bname = solve_mt_gf2(
                use,
                stop=128,
                max_bad=16,
                n_threads=n_threads,
                backend=backend,
            )
            gf2_rank, gf2_good, gf2_bad, solver_backend = rk, g_cnt, b_cnt, bname
            if bname == "numpy_m4ri" and attempt_idx == 0:
                notes.append("No C compiler available; used pure-NumPy M4RI GF(2) fallback (~5s vs ~0.3s with C99).")
            if g_cnt >= 100 and b_cnt == 0 and rk >= 19937 - MAX_NULL_DIM:
                raw_gf2 = mt19937_raw_from_state(key_u32, len(x_buf) + 64)
                # Independent correlation check across sampled + held-out modules!
                held_rhos: list[float] = []
                all_rhos: list[float] = []
                for pm in plan_loaded:
                    rel = pm.stream_offset - st_off
                    sz = pm.rank * pm.in_dim
                    a0_m = kaiming_uniform_from_raw(raw_gf2[rel : rel + sz], pm.in_dim)
                    am = pm.a_tensor.numpy().ravel()  # type: ignore[union-attr]
                    den = float(np.linalg.norm(am) * np.linalg.norm(a0_m))
                    if den > 1e-12:
                        r_val = float(np.dot(am, a0_m) / den)
                        all_rhos.append(r_val)
                        if pm.held_out:
                            held_rhos.append(r_val)
                ok_held = (bool(held_rhos) and float(np.mean(held_rhos)) >= 0.35) or (
                    not held_rhos and bool(all_rhos) and float(np.mean(all_rhos)) >= 0.50
                )
                if ok_held:
                    recovered_stream_raw = raw_gf2
                    stream_base_offset = st_off
                    extra_draws = 0
                    state_sha256 = hashlib.sha256(key_u32.tobytes()).hexdigest()
                    method = "gf2_state"
                    break
            if not band_clip:
                break

    # Populate per-module telemetry & compute Layer-0 rewound dA = A - c * A_0
    mod_records: list[RewindModuleRecord] = []
    all_rhos_final: list[float] = []
    held_rhos_final: list[float] = []
    scales_final: list[float] = []
    drifts_final: list[float] = []
    l0_pairs: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor | None]] = []

    for pm in plan_loaded:
        a_t = pm.a_tensor  # type: ignore[assignment]
        a_np = a_t.numpy()  # type: ignore[union-attr]
        k_val = _pearson_kurtosis(a_np)
        exp_std = 1.0 / math.sqrt(3.0 * float(pm.in_dim))
        sr_val = float(np.std(a_np)) / exp_std

        rho_f: float | None = None
        c_f: float | None = None
        drift_f: float | None = None

        if recovered_stream_raw is not None:
            rel = pm.stream_offset + (extra_draws or 0) - stream_base_offset
            sz = pm.rank * pm.in_dim
            if 0 <= rel and rel + sz <= recovered_stream_raw.size:
                a0_flat = kaiming_uniform_from_raw(recovered_stream_raw[rel : rel + sz], pm.in_dim)
                a0_t = torch.from_numpy(a0_flat.reshape(pm.rank, pm.in_dim).copy())
                a0_sq = float((a0_t * a0_t).sum().item())
                a_norm = float(a_t.norm().item())  # type: ignore[union-attr]
                a0_norm = math.sqrt(a0_sq)
                if a0_sq > 1e-18 and a_norm > 1e-12:
                    dot_val = float((a_t * a0_t).sum().item())  # type: ignore[union-attr]
                    rho_v = dot_val / (a_norm * a0_norm)
                    c_v = dot_val / a0_sq
                    da_t = a_t - c_v * a0_t  # type: ignore[operator]
                    drift_v = float(da_t.norm().item()) / a_norm
                    rho_f = round(rho_v, 5)
                    c_f = round(c_v, 6)
                    drift_f = round(drift_v, 5)
                    all_rhos_final.append(rho_v)
                    if pm.held_out:
                        held_rhos_final.append(rho_v)
                    scales_final.append(c_v)
                    drifts_final.append(drift_v)
                    pm_leaf = pm.module.rsplit(".", 1)[-1]
                    if pm.layer == 0 and (pm.module in _L0_ATTN_IN_MODS or pm.module in _L0_MLP_IN_MODS or pm_leaf in _L0_ATTN_IN_MODS or pm_leaf in _L0_MLP_IN_MODS):
                        l0_pairs.append((pm.module, a_t, da_t, pm.b_tensor))  # type: ignore[arg-type]
                        if _out_l0_rewound is not None:
                            _out_l0_rewound[pm.module] = da_t.detach().cpu().float()

        mod_records.append(
            RewindModuleRecord(
                layer=pm.layer,
                module=pm.module,
                rank=pm.rank,
                in_dim=pm.in_dim,
                out_dim=pm.out_dim,
                stream_offset=pm.stream_offset,
                held_out=pm.held_out,
                rho=rho_f,
                scale_c=c_f,
                drift_ratio=drift_f,
                kurtosis=round(k_val, 4) if math.isfinite(k_val) else None,
                std_ratio=round(sr_val, 4),
            )
        )

    # Determine verdict
    if method == "seed_scan":
        verdict = "SEED_RECOVERED"
    elif method == "gf2_state":
        verdict = "STATE_RECOVERED_GF2"
    elif (
        is_declared_uniform
        and med_r >= 8
        and len(kurt_vals) >= 4
        and min_k is not None
        and min_k >= 2.50
    ):
        verdict = "NON_UNIFORM_OR_ROTATED_A"
        issue_tags.append(f"NON_UNIFORM_OR_ROTATED_A(min_kurtosis={min_k:.3f},r={med_r})")
        notes.append(
            f"All {len(kurt_vals)} sampled lora_A modules have Pearson kurtosis >= {min_k:.3f} "
            f"(expected ~1.80 for Kaiming Uniform vs ~{exp_rot_k:.2f} under Haar O({med_r}) gauge rotation or ~3.00 for Gaussian)."
        )
    else:
        verdict = "RECOVERY_FAILED"
        if pool_elems < 21_500 and allow_gf2:
            notes.append(
                f"Only {pool_elems} non-down_proj lora_A elements available (< 21,500 needed for unknown-seed GF(2) state recovery); only seed scan ran."
            )
        else:
            notes.append(
                "Could not recover CPU MT19937 initialization (possible causes: heavy training drift, CUDA Philox initialization, "
                "non-standard module order/init, or a secret seed + gauge rotation)."
            )

    # Optional Layer-0 denoised input decoding
    decode_res: RewindInputDecodeResult | None = None
    total_mb = mb_adapter
    if decode_input and recovered_stream_raw is not None:
        eff_base = base_model or cfg_base
        if not eff_base:
            notes.append("--decode-input requested but no --base provided and adapter_config.json lacks base_model_name_or_path.")
        elif not l0_pairs:
            notes.append("--decode-input requested but no Layer-0 input modules (q/k/v/gate/up) were found in this adapter.")
        else:
            decode_res = _decode_layer0_inputs(
                eff_base,
                l0_pairs,
                base_revision=base_revision,
                top_k=top_k,
                null_trials=null_trials,
            )
            total_mb += decode_res.streamed_base_mb
            notes.extend(decode_res.notes)

    return RewindReport(
        target=target,
        verdict=verdict,
        method=method,
        solver_backend=solver_backend,
        init_lora_weights_declared=init_decl,
        recovered_seed=recovered_seed,
        extra_draws=extra_draws,
        state_sha256=state_sha256,
        gf2_rank=gf2_rank,
        gf2_consistent=gf2_good,
        gf2_inconsistent=gf2_bad,
        mean_rho=round(float(np.mean(all_rhos_final)), 5) if all_rhos_final else None,
        heldout_rho=round(float(np.mean(held_rhos_final)), 5) if held_rhos_final else None,
        median_scale_c=round(float(np.median(scales_final)), 6) if scales_final else None,
        median_drift_ratio=round(float(np.median(drifts_final)), 5) if drifts_final else None,
        min_kurtosis=min_k,
        median_kurtosis=med_k,
        max_kurtosis=max_k,
        median_std_ratio=med_sr,
        expected_rotated_kurtosis=exp_rot_k,
        n_modules_sampled=len(plan_loaded),
        n_elements_pooled=pool_elems,
        verified_seed=verify_seed,
        verify_seed_match=verify_match,
        verify_seed_rho=verify_rho,
        verify_seed_z=verify_z,
        modules=mod_records,
        input_decode=decode_res,
        issue_tags=issue_tags,
        notes=notes,
        resolved_commit=src.resolved_commit,
        elapsed_sec=round(time.time() - t0, 2),
        streamed_mb=round(total_mb, 3),
        coverage={
            "adapter_name": chosen_adapter,
            "has_config": src.has_config,
            "allow_gf2": allow_gf2,
            "decode_input": decode_input,
        },
    )


def verify_merged_birth_cert(
    merged_model: str,
    base_model: str,
    *,
    seed: int,
    rank: int,
    layer: int = 0,
    module: str = "self_attn.q_proj",
    target_modules: list[str] | None = None,
    extra_draws: int = 0,
    null_trials: int = 200,
    revision: str = "main",
    base_revision: str = "main",
) -> BirthCertReport:
    """Verify a zero-perturbation LoRA ``A_0`` birth-certificate seed on a BF16-merged checkpoint.

    Measures the mean squared canonical correlation ``||Q_delta^T Q_A0||_F^2 / r`` between the
    top-``r`` right singular subspace of ``DeltaW = W_merged - W_base`` and ``rowspan(A_0(seed))``
    against ``null_trials`` independent random seeds (guaranteed disjoint from ``seed`` mod 2^32).
    """
    t0 = time.time()
    if int(null_trials) < 16:
        raise ValueError(f"null_trials must be >= 16 (got {null_trials})")
    if int(layer) < 0:
        raise ValueError(f"layer must be >= 0 (got {layer})")

    m_src = _ArchSource(merged_model, revision=revision)
    b_src = _ArchSource(base_model, revision=base_revision)

    key = f"model.layers.{int(layer)}.{module}.weight"
    m_tens, mb_m = m_src.load_tensors([key])
    b_tens, mb_b = b_src.load_tensors([key])
    if key not in m_tens or key not in b_tens:
        raise ValueError(f"Could not load {key!r} from both merged and base checkpoints.")

    w_m = m_tens[key].detach().cpu().float()
    w_b = b_tens[key].detach().cpu().float()
    if w_m.shape != w_b.shape or w_m.ndim != 2:
        raise ValueError(f"Shape mismatch on {key!r}: {list(w_m.shape)} vs {list(w_b.shape)}")

    do, di = int(w_m.shape[0]), int(w_m.shape[1])
    if rank <= 0 or rank > min(do, di):
        raise ValueError(f"Invalid rank {rank} for matrix shape {list(w_m.shape)}")

    if not (bool(torch.isfinite(w_m).all().item()) and bool(torch.isfinite(w_b).all().item())):
        return BirthCertReport(
            merged_model=merged_model,
            base_model=base_model,
            verdict="NON_FINITE_WEIGHTS",
            seed=int(seed),
            layer=int(layer),
            module=module,
            rank=int(rank),
            in_dim=di,
            out_dim=do,
            overlap=0.0,
            chance_overlap=round(float(rank) / float(di), 6),
            null_mean=0.0,
            null_std=0.0,
            z_score=0.0,
            delta_rel_norm=0.0,
            null_trials=int(null_trials),
            merged_commit=m_src.resolved_commit,
            base_commit=b_src.resolved_commit,
            elapsed_sec=round(time.time() - t0, 2),
            streamed_mb=round(mb_m + mb_b, 3),
            notes=["Non-finite values (NaN/Inf) found in merged or base tensor."],
        )

    # Compute exact cumulative MT19937 stream offset for (layer, module)
    mod_leaf = module.rsplit(".", 1)[-1]
    if target_modules:
        mod_rank_order = {m: idx for idx, m in enumerate(_PEFT_MODULE_ORDER)}
        norm_targets = sorted(
            {m.rsplit(".", 1)[-1] for m in target_modules},
            key=lambda m: (mod_rank_order.get(m, 999), m),
        )
        if mod_leaf not in norm_targets:
            raise ValueError(f"Module {mod_leaf!r} must be included in target_modules={norm_targets}.")
        # Map each leaf to its full subpath prefix using base model header shapes
        leaf_to_subpath: dict[str, str] = {}
        for leaf in norm_targets:
            for sub_prefix in ("self_attn", "mlp"):
                cand_k = f"model.layers.0.{sub_prefix}.{leaf}.weight"
                if b_src.get_shape(cand_k) is not None:
                    leaf_to_subpath[leaf] = f"{sub_prefix}.{leaf}"
                    break
            if leaf == mod_leaf and leaf not in leaf_to_subpath:
                leaf_to_subpath[leaf] = module
        cum_pos = int(extra_draws)
        found_target = False
        for l_idx in range(0, int(layer) + 1):
            for leaf in norm_targets:
                sub = leaf_to_subpath.get(leaf)
                if sub is None:
                    raise ValueError(
                        f"Could not resolve base shape for target module {leaf!r} while computing birth-cert offset."
                    )
                sh_l = b_src.get_shape(f"model.layers.{l_idx}.{sub}.weight")
                if sh_l is None or len(sh_l) != 2:
                    raise ValueError(f"Missing 2D base tensor model.layers.{l_idx}.{sub}.weight for offset computation.")
                l_do, l_di = int(sh_l[0]), int(sh_l[1])
                cum_pos += rank * l_di + rank * l_do
                if l_idx == int(layer) and leaf == mod_leaf:
                    found_target = True
                    break
                cum_pos += rank * l_di
            if found_target:
                break
        off = cum_pos
    elif int(layer) == 0 and mod_leaf in ("q_proj", "qkv_proj"):
        off = int(rank * di + rank * do + extra_draws)
    elif int(extra_draws) != 0:
        off = int(rank * di + rank * do + extra_draws)
    else:
        raise ValueError(
            f"Cannot infer cumulative MT19937 stream offset for layer={layer}, module={module!r} without "
            "target_modules (the full list of LoRA target modules) or an explicit extra_draws offset."
        )

    if off < 0:
        raise ValueError(f"Computed negative stream offset {off} from extra_draws={extra_draws}")

    delta = w_m - w_b
    if not bool(torch.isfinite(delta).all().item()):
        return BirthCertReport(
            merged_model=merged_model,
            base_model=base_model,
            verdict="NON_FINITE_WEIGHTS",
            seed=int(seed),
            layer=int(layer),
            module=module,
            rank=int(rank),
            in_dim=di,
            out_dim=do,
            overlap=0.0,
            chance_overlap=round(float(rank) / float(di), 6),
            null_mean=0.0,
            null_std=0.0,
            z_score=0.0,
            delta_rel_norm=0.0,
            null_trials=int(null_trials),
            merged_commit=m_src.resolved_commit,
            base_commit=b_src.resolved_commit,
            elapsed_sec=round(time.time() - t0, 2),
            streamed_mb=round(mb_m + mb_b, 3),
            notes=["Overflow to Inf/NaN when subtracting base tensor from merged tensor."],
        )
    delta_norm = float(delta.norm().item())
    base_norm = float(w_b.norm().item())
    rel_norm = delta_norm / max(base_norm, 1e-12)
    if delta_norm <= 1e-12:
        return BirthCertReport(
            merged_model=merged_model,
            base_model=base_model,
            verdict="NO_DELTA",
            seed=int(seed),
            layer=int(layer),
            module=module,
            rank=int(rank),
            in_dim=di,
            out_dim=do,
            overlap=0.0,
            chance_overlap=round(float(rank) / float(di), 6),
            null_mean=0.0,
            null_std=0.0,
            z_score=0.0,
            delta_rel_norm=0.0,
            null_trials=int(null_trials),
            merged_commit=m_src.resolved_commit,
            base_commit=b_src.resolved_commit,
            elapsed_sec=round(time.time() - t0, 2),
            streamed_mb=round(mb_m + mb_b, 3),
            notes=["Merged and base tensors are identical at this layer/module."],
        )

    _, _, vt = torch.linalg.svd(delta, full_matrices=False)
    q_delta = vt[:rank].T.contiguous().numpy().astype(np.float64)  # (di, r)

    def _subspace_overlap(sd: int) -> float:
        raw = mt19937_raw_from_seed(sd, off + rank * di)
        a0 = uniform_m1_1_from_raw(raw[off : off + rank * di]).reshape(rank, di).astype(np.float64)
        q_a0, _ = np.linalg.qr(a0.T, mode="reduced")
        c = q_delta.T @ q_a0
        return float(np.sum(c * c) / float(rank))

    obs = _subspace_overlap(int(seed))
    seed_u32 = int(seed) & 0xFFFFFFFF
    null_seeds: list[int] = []
    cand_u32 = (seed_u32 + 1_000_003) & 0xFFFFFFFF
    while len(null_seeds) < int(null_trials):
        if cand_u32 != seed_u32:
            null_seeds.append(cand_u32)
        cand_u32 = (cand_u32 + 7919) & 0xFFFFFFFF

    null_vals = np.array([_subspace_overlap(ns) for ns in null_seeds], dtype=np.float64)
    n_mean = float(np.mean(null_vals))
    n_std = float(np.std(null_vals))
    z = (obs - n_mean) / max(n_std, 1e-12)
    verdict = "BIRTH_CERT_VERIFIED" if (z >= 8.0 and obs > 2.0 * (float(rank) / float(di))) else "BIRTH_CERT_NOT_FOUND"

    return BirthCertReport(
        merged_model=merged_model,
        base_model=base_model,
        verdict=verdict,
        seed=int(seed),
        layer=int(layer),
        module=module,
        rank=int(rank),
        in_dim=di,
        out_dim=do,
        overlap=round(obs, 5),
        chance_overlap=round(float(rank) / float(di), 6),
        null_mean=round(n_mean, 5),
        null_std=round(n_std, 6),
        z_score=round(z, 1),
        delta_rel_norm=round(rel_norm, 6),
        null_trials=int(null_trials),
        merged_commit=m_src.resolved_commit,
        base_commit=b_src.resolved_commit,
        elapsed_sec=round(time.time() - t0, 2),
        streamed_mb=round(mb_m + mb_b, 3),
        notes=[
            "Zero-perturbation A_0 rowspan birth certificates survive BF16 merges and random GL(r) gauge rotations, "
            "but are attenuated by 4-bit post-merge quantization against a BF16 base."
        ],
    )
