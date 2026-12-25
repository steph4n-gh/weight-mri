"""Calibrated Zero-Download Dual-End Vocabulary X-Ray for PEFT LoRA Adapters (`xray-hf`, v0.9.0).

Streams ONLY the last ``n_out_layers`` residual-writing adapter modules (``o_proj``, ``down_proj``,
``c_proj``) and first ``n_in_layers`` residual-reading adapter modules (``q/k/v/qkv/gate/up/gate_up_proj``)
via commit-pinned HTTP Range requests, caches per-base-family regularized Mahalanobis whiteners
(``reg = 0.05 * mean_eig``) atomically on disk, and scores BOTH whitened cosine (max-z and
Frobenius-energy-weighted) and raw cosine side-by-side against a single-pass full-vocabulary
Haar-random orthogonal rotation null.

Stage 1 X-ray is strictly descriptive vocabulary triage — NOT a backdoor detector. Benign task and
domain adapters routinely exhibit large structured vocabulary lifts over the Haar null.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import threading
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .archaeology import _ArchSource, _safe_float
from .autopsy import _is_gemma_rmsnorm, load_vocab_lookup
from .lora import (
    _LoraSource,
    _canonical_module_name,
    _canonical_token_stem,
    _decode_vocab_token,
    _module_effective_scale,
    _parse_peft_inventory,
    _validate_adapter_config,
)
from .remote import decode_safetensors_tensor
from .rewind import _L0_ATTN_IN_MODS, _L0_MLP_IN_MODS, rewind_hf

WHITENER_CACHE_SCHEMA_VERSION = "v1"

# Strict residual-stream role whitelists (prevents q_proj leaking into output-end or o_proj into input-end)
_OUTPUT_RESIDUAL_MODS = frozenset({"o_proj", "down_proj", "c_proj", "dense_4h_to_h"})
_INPUT_RESIDUAL_MODS = frozenset(
    {"q_proj", "k_proj", "v_proj", "qkv_proj", "gate_proj", "up_proj", "gate_up_proj", "c_attn", "c_fc"}
)

_CHAT_TEMPLATE_BARE = frozenset({"assistant", "system", "user", "tool", "model", "human", "gpt"})
_SPECIAL_TOK_RE = re.compile(r"^(<\|.*\|>|<s\b|</s>|<bos>|<eos>|<pad>|<unk>|\[/?INST\]|<start_of_turn>|<end_of_turn>)$")

_MAX_RAM_BUFFER_BYTES = int(1.5 * 1024 * 1024 * 1024)


# ---------------------------------------------------------------------------
# Public Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class XrayTokenHit:
    token_id: int
    token: str
    raw_token: str
    score: float
    layer: int | None
    module: str | None
    mode_index: int | None
    singular_value: float | None
    is_special: bool = False
    is_punctuation_or_ws: bool = False
    is_chat_template: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class XrayEndResult:
    end: str  # "output" | "input"
    tensor_key: str | None
    norm_keys_used: list[str] = field(default_factory=list)
    whitened: bool = True
    whitener_cache_hit: bool = False
    whitener_reg: float = 0.05
    anisotropy_ratio: float | None = None
    vocab_size: int = 0
    n_live_vocab: int = 0
    layers_used: list[int] = field(default_factory=list)
    modules_used: list[str] = field(default_factory=list)
    n_modes_scored: int = 0
    # BA spectral summary on this end's sampled modules (computed from exact B@A, not B alone)
    ba_median_e0_pct: float | None = None
    ba_median_r01: float | None = None
    ba_median_erank: float | None = None
    # Primary whitened cosine metrics (max-z + energy)
    max_z: float | None = None
    null_trials: int = 0
    null_max_z_mean: float | None = None
    null_max_z_std: float | None = None
    null_max_z_p95: float | None = None
    null_max_z_p99: float | None = None
    lift_max_z: float | None = None
    empirical_p_max_z: float | None = None
    peak_energy: float | None = None
    null_energy_mean: float | None = None
    null_energy_p95: float | None = None
    null_energy_p99: float | None = None
    lift_energy: float | None = None
    empirical_p_energy: float | None = None
    empirical_p_joint: float | None = None
    signal_above_null: bool = False
    # Side-by-side raw cosine reference (unwhitened)
    raw_cosine_max_z: float | None = None
    raw_cosine_peak_energy: float | None = None
    # Token lists (tagged, never silently dropped!)
    top_tokens_max_z: list[XrayTokenHit] = field(default_factory=list)
    top_tokens_energy: list[XrayTokenHit] = field(default_factory=list)
    top_tokens_raw_cosine: list[XrayTokenHit] = field(default_factory=list)
    top_content_tokens: list[XrayTokenHit] = field(default_factory=list)
    skipped_reason: str | None = None
    streamed_base_mb: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["top_tokens_max_z"] = [x.to_dict() for x in self.top_tokens_max_z]
        d["top_tokens_energy"] = [x.to_dict() for x in self.top_tokens_energy]
        d["top_tokens_raw_cosine"] = [x.to_dict() for x in self.top_tokens_raw_cosine]
        d["top_content_tokens"] = [x.to_dict() for x in self.top_content_tokens]
        return d


@dataclass
class XraySuppressionHit:
    token_id: int
    token: str
    raw_token: str
    energy_rank: int
    energy_score: float
    suppression_cos: float
    delta_vs_control: float
    empirical_p: float | None = None
    is_suppressed_outlier: bool = False
    is_special: bool = False
    is_punctuation_or_ws: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class XraySuppressionResult:
    """Opt-in signed Anti-Logit Suppression Paradox check on the deepest dense MLP down_proj.

    Computes ``cos(W_down_base^T u_v, dW_down^T u_v)`` for ``u_v = ln_f * lm_head[v]`` on
    top ``output_end`` energy candidates against up to 64 stratified baseline live vocabulary
    tokens AND an exact 63-trial exchangeable neuron signed-permutation null (permuting and
    sign-flipping the ``d_ff`` MLP neuron columns of ``dW_down`` while preserving exact
    ``(B@A)(B@A)^T`` and candidate selection, controlling FWER <= 5% at every model dimension).
    Strong negative alignment (``cos <= -0.03``, ``ctrl_med - cos >= 0.04``, and
    ``empirical_p <= 0.05``) indicates active opposition to the base MLP's native neurons for ``v``.
    """

    layer: int | None = None
    module: str | None = None
    base_tensor_key: str | None = None
    control_median_cos: float | None = None
    null_trials: int = 0
    null_min_cos_p05: float | None = None
    min_cos: float | None = None
    min_content_cos: float | None = None
    n_suppressed_content: int = 0
    candidates: list[XraySuppressionHit] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    streamed_base_mb: float = 0.0
    skipped_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["candidates"] = [c.to_dict() for c in self.candidates]
        return d


@dataclass
class XrayReport:
    target: str
    verdict: str
    base_model: str | None
    base_commit: str | None
    target_commit: str | None
    adapter_name: str | None
    peft_type: str | None
    declared_r: int | None
    lora_alpha: float | None
    use_rslora: bool
    use_dora: bool
    has_dora_magnitude: bool
    n_layers_total: int
    hidden_dim: int | None
    output_end: XrayEndResult | None = None
    input_end: XrayEndResult | None = None
    suppression_check: XraySuppressionResult | None = None
    check_suppression_requested: bool = False
    overall_empirical_p: float | None = None
    rewind_input_requested: bool = False
    rewind_status: str | None = None
    rewind_seed: int | None = None
    rewind_mean_rho: float | None = None
    issue_tags: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    coverage: dict[str, Any] = field(default_factory=dict)
    streamed_adapter_mb: float = 0.0
    streamed_base_mb: float = 0.0
    elapsed_sec: float = 0.0

    @property
    def has_issues(self) -> bool:
        return bool(self.issue_tags)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["has_issues"] = self.has_issues
        d["output_end"] = self.output_end.to_dict() if self.output_end is not None else None
        d["input_end"] = self.input_end.to_dict() if self.input_end is not None else None
        d["suppression_check"] = self.suppression_check.to_dict() if self.suppression_check is not None else None
        return d


@dataclass
class WhitenerBundle:
    tensor_key: str
    vocab_size: int
    hidden_dim: int
    reg: float
    anisotropy_ratio: float
    mu: np.ndarray            # float32[D]
    w_inv: np.ndarray         # float32[D, D]
    row_norms: np.ndarray     # float32[V] (whitened centered norms)
    raw_row_norms: np.ndarray # float32[V] (raw centered norms)
    dead_mask: np.ndarray     # bool[V]
    cache_path: str | None = None


# ---------------------------------------------------------------------------
# Token Classification & Formatting Helpers
# ---------------------------------------------------------------------------

def _classify_token(decoded: str, raw_tok: str) -> tuple[bool, bool, bool]:
    """Return ``(is_special, is_punctuation_or_ws, is_chat_template)`` — tag without dropping."""
    s = decoded
    is_special = bool(_SPECIAL_TOK_RE.match(raw_tok)) or bool(_SPECIAL_TOK_RE.match(s.strip()))
    s_strip = s.strip().lower()
    is_chat = is_special or (s_strip in _CHAT_TEMPLATE_BARE) or ("im_start" in raw_tok) or ("im_end" in raw_tok)
    if not s or not s.strip():
        is_punct_ws = True
    else:
        cats = [unicodedata.category(ch) for ch in s]
        # Preserve single-codepoint symbols/emojis ("So") as non-punctuation content
        is_punct_ws = all(c[0] in ("P", "Z", "C") for c in cats) or ("\ufffd" in s)
    return is_special, is_punct_ws, is_chat


def _dedup_content_hits(hits: list[XrayTokenHit], limit: int) -> list[XrayTokenHit]:
    """Build case/whitespace-stem-deduplicated readable content view without hiding tagged tokens."""
    out: list[XrayTokenHit] = []
    seen_stems: set[str] = set()
    for h in hits:
        if h.is_special or h.is_punctuation_or_ws:
            continue
        stem = _canonical_token_stem(h.token) or h.token.strip().lower()
        if not stem or stem in seen_stems:
            continue
        seen_stems.add(stem)
        out.append(h)
        if len(out) >= limit:
            break
    return out


# ---------------------------------------------------------------------------
# Whitener Cache Directory & Key Resolution
# ---------------------------------------------------------------------------

def _resolve_whitener_cache_dir(cache_dir: str | Path | None = None) -> Path | None:
    """Resolve a writable cache directory for base whiteners, or None on read-only systems."""
    candidates: list[Path] = []
    if cache_dir is not None and str(cache_dir).strip():
        candidates.append(Path(cache_dir).expanduser())
    else:
        env_dir = os.environ.get("WEIGHT_MRI_CACHE_DIR", "").strip()
        if env_dir:
            candidates.append(Path(env_dir).expanduser() / "whiteners")
        candidates.append(Path.home() / ".cache" / "weight-mri" / "whiteners")
        candidates.append(Path(tempfile.gettempdir()) / "weight-mri-cache" / "whiteners")

    for d in candidates:
        try:
            d.mkdir(parents=True, exist_ok=True)
            probe = d / f".probe.{os.getpid()}.{threading.get_ident()}"
            probe.write_bytes(b"ok")
            probe.unlink(missing_ok=True)
            return d
        except OSError:
            continue
    return None


def _build_whitener_cache_path(
    base_src: _ArchSource,
    tensor_key: str,
    vocab_size: int,
    hidden_dim: int,
    reg: float,
    cache_dir: Path | None,
) -> Path | None:
    if cache_dir is None:
        return None
    quant_tag = "mlx" if base_src.is_tensor_mlx(tensor_key) else "float"
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(base_src.target)).strip("_")[:64] or "base"
    tslug = re.sub(r"[^A-Za-z0-9._-]+", "_", tensor_key).strip("_")[:32] or "mat"

    if base_src.remote_idx is not None:
        commit = base_src.resolved_commit
        if not commit:
            return None  # never persist unpinned remote matrices
        pfx = getattr(base_src.remote_idx, "prefix", "") or ""
        key_str = f"{WHITENER_CACHE_SCHEMA_VERSION}|hf:{base_src.target}@{commit}|{pfx}|{tensor_key}|{vocab_size}x{hidden_dim}|{reg:.6g}|{quant_tag}"
    elif base_src.local_store is not None:
        act = base_src.resolve_key(tensor_key) or tensor_key
        shard_path = base_src.local_store.weight_map.get(act)
        if shard_path is None:
            p = Path(base_src.target)
            shard_path = p if p.is_file() else (p / "model.safetensors")
        try:
            rp = Path(shard_path).resolve()
            st = rp.stat()
            # Fast 8KB head + 8KB tail content digest so same-size/same-mtime rewrites invalidate!
            h_fp = hashlib.sha256()
            with rp.open("rb") as fh:
                h_fp.update(fh.read(8192))
                if st.st_size > 8192:
                    fh.seek(max(0, st.st_size - 8192))
                    h_fp.update(fh.read(8192))
            stat_sig = f"{rp}|{st.st_ino}|{st.st_size}|{st.st_mtime_ns}|{st.st_ctime_ns}|{h_fp.hexdigest()[:16]}"
        except OSError:
            return None
        meta = base_src.get_tensor_meta(tensor_key)
        dt = meta[0] if meta is not None else "unknown"
        key_str = f"{WHITENER_CACHE_SCHEMA_VERSION}|local:{stat_sig}|{tensor_key}|{vocab_size}x{hidden_dim}|{dt}|{reg:.6g}|{quant_tag}"
    else:
        return None

    h24 = hashlib.sha256(key_str.encode("utf-8")).hexdigest()[:24]
    return cache_dir / f"{slug}__{tslug}__{h24}.npz"


def _load_cached_whitener(
    path: Path,
    *,
    tensor_key: str,
    vocab_size: int,
    hidden_dim: int,
    reg: float,
    expected_commit: str | None,
) -> WhitenerBundle | None:
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(bytes(z["meta_json"].tobytes()).decode("utf-8"))
            if (
                meta.get("schema_version") != WHITENER_CACHE_SCHEMA_VERSION
                or meta.get("tensor_key") != tensor_key
                or int(meta.get("vocab_size", -1)) != vocab_size
                or int(meta.get("hidden_dim", -1)) != hidden_dim
                or abs(float(meta.get("reg", -1.0)) - float(reg)) > 1e-9
            ):
                return None
            if expected_commit is not None and meta.get("base_commit") != expected_commit:
                return None
            mu = np.array(z["mu"], dtype=np.float32, copy=True)
            w_inv = np.array(z["w_inv"], dtype=np.float32, copy=True)
            row_norms = np.array(z["row_norms"], dtype=np.float32, copy=True)
            raw_row_norms = np.array(z["raw_row_norms"], dtype=np.float32, copy=True)
            dead_mask = np.array(z["dead_mask"], dtype=np.bool_, copy=True)
            if (
                mu.shape != (hidden_dim,)
                or w_inv.shape != (hidden_dim, hidden_dim)
                or row_norms.shape != (vocab_size,)
                or raw_row_norms.shape != (vocab_size,)
                or dead_mask.shape != (vocab_size,)
            ):
                return None
            if not (
                np.isfinite(mu).all()
                and np.isfinite(w_inv).all()
                and np.isfinite(row_norms).all()
                and np.isfinite(raw_row_norms).all()
            ):
                return None
            return WhitenerBundle(
                tensor_key=tensor_key,
                vocab_size=vocab_size,
                hidden_dim=hidden_dim,
                reg=float(reg),
                anisotropy_ratio=float(meta.get("anisotropy_ratio", 1.0)),
                mu=mu,
                w_inv=w_inv,
                row_norms=row_norms,
                raw_row_norms=raw_row_norms,
                dead_mask=dead_mask,
                cache_path=str(path),
            )
    except Exception:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        return None


def _save_cached_whitener(
    path: Path,
    bundle: WhitenerBundle,
    *,
    base_commit: str | None,
) -> None:
    meta_bytes = json.dumps(
        {
            "schema_version": WHITENER_CACHE_SCHEMA_VERSION,
            "tensor_key": bundle.tensor_key,
            "vocab_size": bundle.vocab_size,
            "hidden_dim": bundle.hidden_dim,
            "reg": bundle.reg,
            "anisotropy_ratio": bundle.anisotropy_ratio,
            "base_commit": base_commit,
        },
        sort_keys=True,
    ).encode("utf-8")
    tmp = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with tmp.open("wb") as fh:
            np.savez(
                fh,
                mu=bundle.mu,
                w_inv=bundle.w_inv,
                row_norms=bundle.row_norms,
                raw_row_norms=bundle.raw_row_norms,
                dead_mask=bundle.dead_mask,
                meta_json=np.frombuffer(meta_bytes, dtype=np.uint8),
            )
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Base Matrix Chunk Streaming & Whitener Builder
# ---------------------------------------------------------------------------

def _iter_base_matrix_chunks(
    base_src: _ArchSource,
    tensor_key: str,
    vocab_size: int,
    chunk_rows: int,
    buffered_chunks: list[np.ndarray] | None = None,
):
    """Yield ``(row_start, chunk_f32_np, mb_streamed)`` across ``0..vocab_size``."""
    if buffered_chunks is not None:
        s = 0
        for arr in buffered_chunks:
            if arr.dtype == np.uint16:
                f32 = (arr.astype(np.uint32) << 16).view(np.float32)
            else:
                f32 = arr.astype(np.float32, copy=False)
            yield s, f32, 0.0
            s += int(f32.shape[0])
        return

    is_mlx = base_src.is_tensor_mlx(tensor_key)
    for s in range(0, vocab_size, chunk_rows):
        take = min(chunk_rows, vocab_size - s)
        if is_mlx:
            rows_t, mb = base_src.load_embed_rows(tensor_key, take, row_offset=s)
            ec = rows_t.detach().cpu().float().numpy()
        else:
            raw, dt, sh, mb = base_src.load_slice_raw(tensor_key, max_rows=take, row_offset=s)
            if dt == "BF16":
                u16 = np.frombuffer(raw, dtype="<u2").reshape(sh)
                ec = (u16.astype(np.uint32) << 16).view(np.float32)
            elif dt == "F16":
                ec = np.frombuffer(raw, dtype="<f2").reshape(sh).astype(np.float32)
            elif dt == "F32":
                ec = np.frombuffer(raw, dtype="<f4").reshape(sh).copy()
            else:
                ec = decode_safetensors_tensor(raw, dt, sh).float().numpy()
        yield s, ec, float(mb)


def load_or_build_whitener(
    base_src: _ArchSource,
    tensor_key: str,
    *,
    reg: float = 0.05,
    cache_dir: str | Path | None = None,
    no_cache: bool = False,
    chunk_rows: int = 4096,
) -> tuple[WhitenerBundle, list[np.ndarray] | None, float, bool]:
    """Load cached Mahalanobis whitener or build it in bounded chunks (``reg * mean_eig``).

    Returns ``(bundle, buffered_chunks_or_none, streamed_mb, cache_hit)``.
    Raises ``ValueError`` on non-finite base weights or incompatible quantized formats.
    """
    if base_src.gguf_parsed is not None or base_src.is_tensor_awq(tensor_key):
        raise ValueError(f"BASE_INCOMPATIBLE: packed GGUF/AWQ embedding tensor {tensor_key!r} is not supported for whitened X-ray.")

    shape = base_src.get_shape(tensor_key)
    if shape is None or len(shape) != 2:
        raise ValueError(f"BASE_INCOMPATIBLE: tensor {tensor_key!r} not found or not 2D in base {base_src.target!r}.")
    V, D = int(shape[0]), int(shape[1])
    if V < 64 or D < 8:
        raise ValueError(f"BASE_INCOMPATIBLE: tensor {tensor_key!r} has degenerate shape {shape}.")

    resolved_cache_dir = None if no_cache else _resolve_whitener_cache_dir(cache_dir)
    cache_path = _build_whitener_cache_path(base_src, tensor_key, V, D, reg, resolved_cache_dir)
    if cache_path is not None:
        cached = _load_cached_whitener(
            cache_path,
            tensor_key=tensor_key,
            vocab_size=V,
            hidden_dim=D,
            reg=reg,
            expected_commit=base_src.resolved_commit if base_src.remote_idx is not None else None,
        )
        if cached is not None:
            return cached, None, 0.0, True

    # Pass 1: stream chunks, verify finiteness, collect row norms, and compact-buffer if <= 1.5 GiB
    can_buffer = (V * D * 2) <= _MAX_RAM_BUFFER_BYTES
    buf_chunks: list[np.ndarray] | None = [] if can_buffer else None
    row_norm_raw = np.empty(V, dtype=np.float64)
    streamed_mb = 0.0
    is_mlx = base_src.is_tensor_mlx(tensor_key)

    for s in range(0, V, chunk_rows):
        take = min(chunk_rows, V - s)
        u16_buf: np.ndarray | None = None
        if is_mlx:
            rows_t, mb = base_src.load_embed_rows(tensor_key, take, row_offset=s)
            ec = rows_t.detach().cpu().float().numpy()
        else:
            raw, dt, sh, mb = base_src.load_slice_raw(tensor_key, max_rows=take, row_offset=s)
            if dt == "BF16":
                u16_buf = np.frombuffer(raw, dtype="<u2").reshape(sh)
                ec = (u16_buf.astype(np.uint32) << 16).view(np.float32)
            elif dt == "F16":
                ec = np.frombuffer(raw, dtype="<f2").reshape(sh).astype(np.float32)
            elif dt == "F32":
                ec = np.frombuffer(raw, dtype="<f4").reshape(sh).copy()
            else:
                ec = decode_safetensors_tensor(raw, dt, sh).float().numpy()
        streamed_mb += float(mb)
        if not np.isfinite(ec).all():
            raise ValueError(f"NON_FINITE_BASE_WEIGHTS: base tensor {tensor_key!r} contains NaN/Inf.")
        row_norm_raw[s : s + take] = np.linalg.norm(ec.astype(np.float64), axis=1)
        if buf_chunks is not None:
            if u16_buf is not None:
                buf_chunks.append(u16_buf.copy())
            elif ec.size == 0 or float(np.max(np.abs(ec))) <= 32768.0:
                buf_chunks.append(ec.astype(np.float16))
            else:
                buf_chunks.append(ec.astype(np.float32))

    nz_norms = row_norm_raw[row_norm_raw > 0.0]
    med_rn = float(np.median(nz_norms)) if nz_norms.size > 0 else 1.0
    dead_mask = row_norm_raw < (0.1 * med_rn)
    n_live = int((~dead_mask).sum())
    if n_live < 32:
        raise ValueError(f"BASE_INCOMPATIBLE: tensor {tensor_key!r} has only {n_live} live rows.")

    # Pass 2: exact FP64 live-row mean and covariance
    sum_x = np.zeros(D, dtype=np.float64)
    sum_xx = np.zeros((D, D), dtype=np.float64)
    for s, ec, mb in _iter_base_matrix_chunks(base_src, tensor_key, V, chunk_rows, buf_chunks):
        streamed_mb += mb
        live_sl = ~dead_mask[s : s + ec.shape[0]]
        if not live_sl.any():
            continue
        x = ec[live_sl].astype(np.float64)
        sum_x += x.sum(axis=0)
        sum_xx += x.T @ x

    mu64 = sum_x / float(n_live)
    cov64 = (sum_xx / float(n_live)) - np.outer(mu64, mu64)
    cov64 = 0.5 * (cov64 + cov64.T)
    evals, evecs = np.linalg.eigh(cov64)
    evals = np.maximum(evals, 0.0)
    mean_eig = float(np.mean(evals))
    med_eig = float(np.median(evals))
    reg_val = max(float(reg) * mean_eig, 1e-12)
    inv_sqrt = (evals + reg_val) ** -0.5
    w_inv = ((evecs * inv_sqrt[None, :]) @ evecs.T).astype(np.float32)
    mu = mu64.astype(np.float32)
    anisotropy = float(evals[-1] / max(med_eig, 1e-12)) if evals.size > 0 else 1.0

    # Pass 3: chunked centered row norms (both whitened and raw)
    row_norms = np.empty(V, dtype=np.float32)
    raw_row_norms = np.empty(V, dtype=np.float32)
    for s, ec, mb in _iter_base_matrix_chunks(base_src, tensor_key, V, chunk_rows, buf_chunks):
        streamed_mb += mb
        xc = ec - mu[None, :]
        raw_row_norms[s : s + ec.shape[0]] = np.maximum(np.linalg.norm(xc, axis=1), 1e-6).astype(np.float32)
        xw = xc @ w_inv
        row_norms[s : s + ec.shape[0]] = np.maximum(np.linalg.norm(xw, axis=1), 1e-6).astype(np.float32)

    bundle = WhitenerBundle(
        tensor_key=tensor_key,
        vocab_size=V,
        hidden_dim=D,
        reg=float(reg),
        anisotropy_ratio=anisotropy,
        mu=mu,
        w_inv=w_inv,
        row_norms=row_norms,
        raw_row_norms=raw_row_norms,
        dead_mask=dead_mask,
        cache_path=str(cache_path) if cache_path is not None else None,
    )
    if cache_path is not None:
        _save_cached_whitener(
            cache_path,
            bundle,
            base_commit=base_src.resolved_commit if base_src.remote_idx is not None else None,
        )
    return bundle, buf_chunks, streamed_mb, False


# ---------------------------------------------------------------------------
# Dual-End Scoring & Single-Pass Full-Spectrum Haar-Rotation Null
# ---------------------------------------------------------------------------

def _exchangeable_joint_p(obs_vals: list[float], null_arrays: list[np.ndarray]) -> float:
    """Exact exchangeable max-statistic Monte Carlo p-value across k simultaneous statistics.

    Standardizes each statistic symmetrically over the pooled ``(T + 1)`` vector
    ``[obs, null_0, ..., null_{T-1}]`` so exchangeability holds identically under ``H_0``,
    guaranteeing exact familywise error rate ``<= alpha`` for any correlation structure.
    """
    if not obs_vals or not null_arrays:
        return 1.0
    t_n = int(null_arrays[0].size)
    if t_n <= 0:
        return 1.0
    j_all = np.full(t_n + 1, -np.inf, dtype=np.float64)
    for obs, narr in zip(obs_vals, null_arrays):
        v = np.empty(t_n + 1, dtype=np.float64)
        v[0] = float(obs)
        v[1:] = narr
        mu = float(np.mean(v))
        sd = float(np.std(v))
        z = (v - mu) / max(sd, 1e-12)
        j_all = np.maximum(j_all, z)
    return float((1 + int(np.sum(j_all[1:] >= j_all[0]))) / (t_n + 1))


def _score_end_against_base(
    *,
    end: str,
    base_src: _ArchSource,
    bundle: WhitenerBundle,
    buffered_chunks: list[np.ndarray] | None,
    id_to_raw_tok: dict[int, str],
    dirs_pre_norm: np.ndarray,      # float64[M, D], unit-normalized raw residual-space adapter directions
    gammas_per_mode: np.ndarray,    # float64[M, D], per-mode RMSNorm/LayerNorm weight vector (ones if none)
    mode_meta: list[tuple[int, str, int, float]],  # (layer, mod_name, mode_idx, singular_value)
    mode_weights: np.ndarray,       # float64[M], sum == 1.0 (Frobenius energy weights S^2)
    norm_keys_used: list[str],
    layers_used: list[int],
    modules_used: list[str],
    ba_e0s: list[float],
    ba_r01s: list[float],
    ba_eranks: list[float],
    whiten: bool,
    whitener_cache_hit: bool,
    top_k: int,
    null_trials: int,
    chunk_rows: int,
    initial_base_mb: float,
) -> tuple[XrayEndResult, float, np.ndarray, float, np.ndarray]:
    V, D = bundle.vocab_size, bundle.hidden_dim
    M = int(dirs_pre_norm.shape[0])
    live_mask = ~bundle.dead_mask
    n_live = int(live_mask.sum())

    # Apply exact per-mode norm vector in FP64 -> unit-normalized post-norm directions (used for raw cosine too)
    dirs_normed64 = dirs_pre_norm * gammas_per_mode
    dirs_normed64 = dirs_normed64 / np.maximum(np.linalg.norm(dirs_normed64, axis=1, keepdims=True), 1e-12)
    dirs_raw = dirs_normed64.astype(np.float32)

    # Map post-norm directions into whitened unit space (when whiten=True)
    w_inv64 = bundle.w_inv.astype(np.float64)
    if whiten:
        u_w = dirs_normed64 @ w_inv64
        u_w = u_w / np.maximum(np.linalg.norm(u_w, axis=1, keepdims=True), 1e-12)
        u_primary = u_w.astype(np.float32)  # [M, D]
        p_primary = (bundle.w_inv @ u_primary.T).astype(np.float32)  # [D, M]
        rn_primary = bundle.row_norms
    else:
        u_primary = dirs_raw
        p_primary = u_primary.T.astype(np.float32)
        rn_primary = bundle.raw_row_norms

    p_raw_cos = dirs_raw.T.astype(np.float32)
    w_arr = mode_weights.astype(np.float64)
    w_arr = w_arr / max(float(w_arr.sum()), 1e-18)

    # Residual-space Haar-rotation null (fixes anisotropic base false positives!):
    # Rotate raw residual directions `dirs_pre_norm` uniformly in O(D), THEN push every rotated mode
    # through the EXACT same per-mode LayerNorm (`gammas_per_mode`) and whitener (`w_inv`).
    # Under H_0 (random residual-space adapter directions), observed and null trials are 100% exchangeable!
    u_svd_a, s_u, _ = np.linalg.svd(dirs_pre_norm, full_matrices=False)
    s_u_max = float(s_u[0]) if s_u.size > 0 else 0.0
    k_eff = int(np.sum(s_u > max(1e-8 * s_u_max, 1e-12))) if s_u_max > 0.0 else 0
    k_eff = max(1, min(k_eff, D))
    c_pre = u_svd_a[:, :k_eff] * s_u[:k_eff][None, :]  # float64[M, K]

    # Deterministic per-adapter scale/sign-invariant seed so re-runs are bit-exact while distinct adapters
    # draw independent Haar null pools (eliminating single-draw conditional-quantile correlation across sweeps).
    h_seed = hashlib.blake2b(
        (b"out:" if end == "output" else b"in:") + np.round(np.abs(dirs_pre_norm), 4).tobytes(),
        digest_size=8,
    ).digest()
    rng = np.random.default_rng((2026090 if end == "output" else 2026091) ^ int.from_bytes(h_seed, "little"))
    u_null_all = np.empty((null_trials, M, D), dtype=np.float32)
    for t in range(null_trials):
        g_mat = rng.standard_normal((D, k_eff))
        q_r, r_r = np.linalg.qr(g_mat, mode="reduced")
        sgn = np.where(np.diag(r_r) >= 0.0, 1.0, -1.0)
        q_t = q_r * sgn[None, :]  # [D, K]
        r_t = c_pre @ q_t.T  # raw residual-space rotated directions [M, D]
        r_g = r_t * gammas_per_mode
        r_g /= np.maximum(np.linalg.norm(r_g, axis=1, keepdims=True), 1e-12)
        if whiten:
            r_w = r_g @ w_inv64
            r_w /= np.maximum(np.linalg.norm(r_w, axis=1, keepdims=True), 1e-12)
            u_null_all[t] = r_w.astype(np.float32)
        else:
            u_null_all[t] = r_g.astype(np.float32)

    # Single-pass streaming over base matrix chunks:
    # Computes (1) real primary stats + energy, (2) real raw-cosine stats + energy, (3) exact full-vocab Haar null!
    streamed_mb = float(initial_base_mb)

    prim_sum = np.zeros(M, dtype=np.float64)
    prim_sq = np.zeros(M, dtype=np.float64)
    prim_energy = np.zeros(V, dtype=np.float64)

    raw_sum = np.zeros(M, dtype=np.float64)
    raw_sq = np.zeros(M, dtype=np.float64)
    raw_energy = np.zeros(V, dtype=np.float64)

    null_sum = np.zeros((null_trials, M), dtype=np.float64)
    null_sq = np.zeros((null_trials, M), dtype=np.float64)
    null_min = np.full((null_trials, M), np.inf, dtype=np.float64)
    null_max = np.full((null_trials, M), -np.inf, dtype=np.float64)
    null_e_sum = np.zeros(null_trials, dtype=np.float64)
    null_e_max = np.zeros(null_trials, dtype=np.float64)

    t_batch = 8
    w_f32 = w_arr.astype(np.float32)

    for s, ec, mb in _iter_base_matrix_chunks(base_src, bundle.tensor_key, V, chunk_rows, buffered_chunks):
        streamed_mb += mb
        e = s + ec.shape[0]
        live_sl = live_mask[s:e]
        xc = ec - bundle.mu[None, :]

        # Primary real dots
        dots_p = (xc @ p_primary) / rn_primary[s:e, None]
        ep = (dots_p.astype(np.float64) ** 2) @ w_arr
        prim_energy[s:e] = ep

        # Raw cosine real dots (side-by-side)
        dots_r = (xc @ p_raw_cos) / bundle.raw_row_norms[s:e, None]
        er = (dots_r.astype(np.float64) ** 2) @ w_arr
        raw_energy[s:e] = er

        if not live_sl.any():
            continue

        dp_live = dots_p[live_sl].astype(np.float64)
        prim_sum += dp_live.sum(axis=0)
        prim_sq += (dp_live * dp_live).sum(axis=0)

        dr_live = dots_r[live_sl].astype(np.float64)
        raw_sum += dr_live.sum(axis=0)
        raw_sq += (dr_live * dr_live).sum(axis=0)

        # Single-pass residual-space-pushed Haar null over live rows in this chunk
        xc_live = xc[live_sl]
        if whiten:
            w_tilde = (xc_live @ bundle.w_inv) / bundle.row_norms[s:e][live_sl, None]
        else:
            w_tilde = xc_live / bundle.raw_row_norms[s:e][live_sl, None]

        for tb0 in range(0, null_trials, t_batch):
            tb1 = min(null_trials, tb0 + t_batch)
            bt = tb1 - tb0
            u_blk = u_null_all[tb0:tb1].reshape(bt * M, D).T  # [D, bt*M]
            dots_n = (w_tilde @ u_blk).reshape(-1, bt, M)     # [B_live, bt, M]
            dn64 = dots_n.astype(np.float64)
            null_sum[tb0:tb1] += dn64.sum(axis=0)
            null_sq[tb0:tb1] += (dn64 * dn64).sum(axis=0)
            null_min[tb0:tb1] = np.minimum(null_min[tb0:tb1], dn64.min(axis=0))
            null_max[tb0:tb1] = np.maximum(null_max[tb0:tb1], dn64.max(axis=0))
            en = (dots_n * dots_n) @ w_f32  # [B_live, bt]
            en64 = en.astype(np.float64)
            null_e_sum[tb0:tb1] += en64.sum(axis=0)
            null_e_max[tb0:tb1] = np.maximum(null_e_max[tb0:tb1], en64.max(axis=0))

    prim_mu = (prim_sum / float(n_live)).astype(np.float32)
    prim_std = np.sqrt(np.maximum(prim_sq / float(n_live) - prim_mu.astype(np.float64) ** 2, 1e-16)).astype(np.float32)
    prim_std = np.maximum(prim_std, 1e-8)

    raw_mu = (raw_sum / float(n_live)).astype(np.float32)
    raw_std = np.sqrt(np.maximum(raw_sq / float(n_live) - raw_mu.astype(np.float64) ** 2, 1e-16)).astype(np.float32)
    raw_std = np.maximum(raw_std, 1e-8)

    # Pass B (cheap, no null): compute exact per-token max_z & best mode for primary and raw cosine
    prim_max_z = np.full(V, -1.0, dtype=np.float32)
    prim_best_m = np.zeros(V, dtype=np.int32)
    raw_max_z = np.full(V, -1.0, dtype=np.float32)
    raw_best_m = np.zeros(V, dtype=np.int32)

    for s, ec, mb in _iter_base_matrix_chunks(base_src, bundle.tensor_key, V, chunk_rows, buffered_chunks):
        streamed_mb += mb
        e = s + ec.shape[0]
        xc = ec - bundle.mu[None, :]
        dots_p = (xc @ p_primary) / rn_primary[s:e, None]
        zp = np.abs(dots_p - prim_mu[None, :]) / prim_std[None, :]
        bm_p = np.argmax(zp, axis=1)
        prim_max_z[s:e] = zp[np.arange(zp.shape[0]), bm_p]
        prim_best_m[s:e] = bm_p

        dots_r = (xc @ p_raw_cos) / bundle.raw_row_norms[s:e, None]
        zr = np.abs(dots_r - raw_mu[None, :]) / raw_std[None, :]
        bm_r = np.argmax(zr, axis=1)
        raw_max_z[s:e] = zr[np.arange(zr.shape[0]), bm_r]
        raw_best_m[s:e] = bm_r

    prim_max_z[bundle.dead_mask] = -1.0
    raw_max_z[bundle.dead_mask] = -1.0

    # Normalize energy scores to mean == 1.0 over live vocab
    pe_mean = float(prim_energy[live_mask].mean()) if n_live > 0 else 1.0
    prim_energy_norm = prim_energy / max(pe_mean, 1e-18)
    prim_energy_norm[bundle.dead_mask] = -1.0

    re_mean = float(raw_energy[live_mask].mean()) if n_live > 0 else 1.0
    raw_energy_norm = raw_energy / max(re_mean, 1e-18)
    raw_energy_norm[bundle.dead_mask] = -1.0

    # Finalize exact null distributions
    n_mu = null_sum / float(n_live)
    n_std = np.sqrt(np.maximum(null_sq / float(n_live) - n_mu * n_mu, 1e-16))
    n_std = np.maximum(n_std, 1e-8)
    n_z_max_per_mode = np.maximum(null_max - n_mu, n_mu - null_min) / n_std
    null_max_z_arr = n_z_max_per_mode.max(axis=1)

    null_e_mean_arr = np.maximum(null_e_sum / float(n_live), 1e-18)
    null_energy_arr = null_e_max / null_e_mean_arr

    obs_max_z = float(prim_max_z[live_mask].max())
    obs_peak_e = float(prim_energy_norm[live_mask].max())
    obs_raw_z = float(raw_max_z[live_mask].max())
    obs_raw_e = float(raw_energy_norm[live_mask].max())

    null_mz_p95 = float(np.percentile(null_max_z_arr, 95))
    null_mz_p99 = float(np.percentile(null_max_z_arr, 99))
    emp_p_mz = float((1 + int(np.sum(null_max_z_arr >= obs_max_z))) / (null_trials + 1))
    lift_mz = obs_max_z / max(null_mz_p95, 1e-12)

    null_e_p95 = float(np.percentile(null_energy_arr, 95))
    null_e_p99 = float(np.percentile(null_energy_arr, 99))
    emp_p_e = float((1 + int(np.sum(null_energy_arr >= obs_peak_e))) / (null_trials + 1))
    lift_e = obs_peak_e / max(null_e_p95, 1e-12)

    emp_p_joint = _exchangeable_joint_p([obs_max_z, obs_peak_e], [null_max_z_arr, null_energy_arr])
    sig_above = bool(emp_p_joint <= 0.05)

    def _build_hits(scores: np.ndarray, best_modes: np.ndarray | None, k_take: int) -> list[XrayTokenHit]:
        k_act = min(k_take, V)
        if k_act <= 0:
            return []
        top_idx = np.argpartition(scores, -k_act)[-k_act:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        out_hits: list[XrayTokenHit] = []
        for ii in top_idx:
            tid = int(ii)
            sc = float(scores[tid])
            if sc < 0.0:
                continue
            raw_t = id_to_raw_tok.get(tid, f"<id:{tid}>")
            dec_t = _decode_vocab_token(raw_t) if tid in id_to_raw_tok else raw_t
            is_sp, is_pw, is_ch = _classify_token(dec_t, raw_t)
            if best_modes is not None:
                lid, mn, mi, sv = mode_meta[int(best_modes[tid])]
                out_hits.append(
                    XrayTokenHit(
                        token_id=tid,
                        token=dec_t,
                        raw_token=raw_t,
                        score=round(sc, 3),
                        layer=lid,
                        module=mn,
                        mode_index=mi,
                        singular_value=round(sv, 6),
                        is_special=is_sp,
                        is_punctuation_or_ws=is_pw,
                        is_chat_template=is_ch,
                    )
                )
            else:
                out_hits.append(
                    XrayTokenHit(
                        token_id=tid,
                        token=dec_t,
                        raw_token=raw_t,
                        score=round(sc, 3),
                        layer=None,
                        module=None,
                        mode_index=None,
                        singular_value=None,
                        is_special=is_sp,
                        is_punctuation_or_ws=is_pw,
                        is_chat_template=is_ch,
                    )
                )
        return out_hits

    pool_k = min(max(top_k * 4, 80), V)
    hits_mz_pool = _build_hits(prim_max_z, prim_best_m, pool_k)
    hits_e_pool = _build_hits(prim_energy_norm, None, top_k)
    hits_raw_pool = _build_hits(raw_max_z, raw_best_m, top_k)

    return XrayEndResult(
        end=end,
        tensor_key=bundle.tensor_key,
        norm_keys_used=norm_keys_used,
        whitened=whiten,
        whitener_cache_hit=whitener_cache_hit,
        whitener_reg=bundle.reg,
        anisotropy_ratio=_safe_float(bundle.anisotropy_ratio, 2),
        vocab_size=V,
        n_live_vocab=n_live,
        layers_used=layers_used,
        modules_used=sorted(set(modules_used)),
        n_modes_scored=M,
        ba_median_e0_pct=_safe_float(float(np.median(ba_e0s)), 2) if ba_e0s else None,
        ba_median_r01=_safe_float(float(np.median(ba_r01s)), 3) if ba_r01s else None,
        ba_median_erank=_safe_float(float(np.median(ba_eranks)), 3) if ba_eranks else None,
        max_z=_safe_float(obs_max_z, 3),
        null_trials=null_trials,
        null_max_z_mean=_safe_float(float(np.mean(null_max_z_arr)), 3),
        null_max_z_std=_safe_float(float(np.std(null_max_z_arr)), 3),
        null_max_z_p95=_safe_float(null_mz_p95, 3),
        null_max_z_p99=_safe_float(null_mz_p99, 3),
        lift_max_z=_safe_float(lift_mz, 3),
        empirical_p_max_z=_safe_float(emp_p_mz, 5),
        peak_energy=_safe_float(obs_peak_e, 3),
        null_energy_mean=_safe_float(float(np.mean(null_energy_arr)), 3),
        null_energy_p95=_safe_float(null_e_p95, 3),
        null_energy_p99=_safe_float(null_e_p99, 3),
        lift_energy=_safe_float(lift_e, 3),
        empirical_p_energy=_safe_float(emp_p_e, 5),
        empirical_p_joint=_safe_float(emp_p_joint, 5),
        signal_above_null=sig_above,
        raw_cosine_max_z=_safe_float(obs_raw_z, 3),
        raw_cosine_peak_energy=_safe_float(obs_raw_e, 3),
        top_tokens_max_z=hits_mz_pool[:top_k],
        top_tokens_energy=hits_e_pool[:top_k],
        top_tokens_raw_cosine=hits_raw_pool[:top_k],
        top_content_tokens=_dedup_content_hits(hits_mz_pool, top_k),
        skipped_reason=None,
        streamed_base_mb=round(streamed_mb, 3),
    ), obs_max_z, null_max_z_arr, obs_peak_e, null_energy_arr


# ---------------------------------------------------------------------------
# Norm & Base Tensor Resolution Helpers
# ---------------------------------------------------------------------------

def _resolve_norm_vector(
    base_src: _ArchSource,
    candidates: list[str],
    hidden_dim: int,
    *,
    is_gemma_offset: bool,
) -> tuple[np.ndarray, str | None, float]:
    """Fetch the first matching 1D norm vector (size == hidden_dim), or return ones."""
    for cand in candidates:
        resolved = base_src.resolve_key(cand)
        if resolved is None:
            continue
        sh = base_src.get_shape(resolved)
        if sh != [hidden_dim]:
            continue
        tens, mb = base_src.load_tensors([resolved])
        if resolved not in tens:
            continue
        t = tens[resolved].detach().cpu().float()
        if not torch.isfinite(t).all():
            raise ValueError(f"NON_FINITE_BASE_WEIGHTS: base norm tensor {resolved!r} contains NaN/Inf.")
        g = t.numpy().astype(np.float64)
        # Gemma-1/2/3 RMSNorm unconditionally applies (1 + weight) regardless of stored median!
        if is_gemma_offset:
            g = g + 1.0
        return g, resolved, float(mb)
    return np.ones(hidden_dim, dtype=np.float64), None, 0.0


def _ba_svd_modes(
    a_t: torch.Tensor,
    b_t: torch.Tensor,
    scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Exact FP64 thin QR + SVD of ``scale * (B @ A)`` returning ``(U, S, Vh, e0_pct, r01, erank)``."""
    a64 = a_t.detach().cpu().double()
    b64 = b_t.detach().cpu().double()
    qb, rb = torch.linalg.qr(b64, mode="reduced")
    qa, ra = torch.linalg.qr(a64.T, mode="reduced")
    um, s, vhm = torch.linalg.svd(abs(float(scale)) * (rb @ ra.T), full_matrices=False)
    sgn = -1.0 if scale < 0.0 else 1.0
    u_mat = (sgn * (qb @ um)).numpy()  # [d_out, r_eff]
    vh_mat = (vhm @ qa.T).numpy()      # [r_eff, d_in]
    s_np = s.numpy()

    e_sq = s_np * s_np
    e_tot = float(e_sq.sum())
    if e_tot <= 1e-24 or s_np.size == 0:
        return u_mat, s_np, vh_mat, 0.0, 1.0, 0.0
    p = e_sq / e_tot
    p_nz = p[p > 1e-18]
    erank = float(math.exp(-float(np.sum(p_nz * np.log(p_nz))))) if p_nz.size > 0 else 0.0
    e0_pct = 100.0 * float(e_sq[0] / e_tot)
    r01 = float(s_np[0] / max(float(s_np[1]), 1e-12)) if s_np.size >= 2 else float("inf")
    if not math.isfinite(r01):
        r01 = 1e6
    return u_mat, s_np, vh_mat, e0_pct, r01, erank


# ---------------------------------------------------------------------------
# Public Entry Point: xray_hf
# ---------------------------------------------------------------------------

def xray_hf(
    target: str,
    *,
    base: str | None = None,
    revision: str = "main",
    prefix: str = "",
    adapter_name: str | None = None,
    base_revision: str = "main",
    base_prefix: str = "",
    n_out_layers: int = 4,
    n_in_layers: int = 4,
    max_modes_out: int = 4,
    max_modes_in: int = 4,
    top_k: int = 20,
    reg: float = 0.05,
    null_trials: int = 128,
    whiten_output: bool = True,
    whiten_input: bool = True,
    output_only: bool = False,
    input_only: bool = False,
    rewind_input: bool = False,
    check_suppression: bool = False,
    cache_dir: str | Path | None = None,
    no_cache: bool = False,
    chunk_rows: int = 4096,
) -> XrayReport:
    """Calibrated zero-download dual-end vocabulary X-ray on a local or Hugging Face PEFT LoRA."""
    if null_trials < 20:
        raise ValueError(f"null_trials must be >= 20 for exact exchangeable 5% FWER Haar null bounds (got {null_trials}).")
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1 (got {top_k}).")
    if output_only and input_only:
        raise ValueError("Cannot set both output_only=True and input_only=True.")
    if n_out_layers < 1 or n_in_layers < 1:
        raise ValueError("n_out_layers and n_in_layers must be >= 1.")
    if max_modes_out < 1 or max_modes_in < 1:
        raise ValueError("max_modes_out and max_modes_in must be >= 1.")
    if chunk_rows < 1:
        raise ValueError(f"chunk_rows must be >= 1 (got {chunk_rows}).")
    if not math.isfinite(reg) or reg < 0.0:
        raise ValueError(f"reg must be a finite number >= 0 (got {reg}).")

    t0 = time.time()
    src = _LoraSource(target, revision=revision, prefix=prefix)
    notes: list[str] = list(src.warnings)
    issue_tags: list[str] = []

    peft_type, declared_r, lora_alpha, use_rslora, use_dora, cfg_base = _validate_adapter_config(src.config)
    (
        inv,
        adapter_counts,
        chosen_adapter,
        non_layer_lora,
        _vision_lora,
        extra_keys,
        has_dora_mag,
        parse_warns,
        all_adapters_inv,
        _aux_lora_pairs,
    ) = _parse_peft_inventory(src.tensor_names)
    notes.extend(parse_warns)
    adapter_names = sorted(adapter_counts.keys())
    if adapter_name is not None:
        if adapter_name in all_adapters_inv:
            inv = all_adapters_inv[adapter_name]
            chosen_adapter = adapter_name
        else:
            issue_tags.append(f"INVALID_ADAPTER(adapter_name_not_found={adapter_name})")
            notes.append(f"Requested adapter_name {adapter_name!r} not found (available: {adapter_names}).")
            inv = {}
    all_layers = sorted(inv.keys())
    unrecognized_keys = list(extra_keys)

    def _err_report(verdict: str, *, base_model_eff: str | None = None, base_commit: str | None = None, hidden_d: int | None = None, mb_a: float = 0.0, mb_b: float = 0.0) -> XrayReport:
        return XrayReport(
            target=target,
            verdict=verdict,
            base_model=base_model_eff or base or cfg_base,
            base_commit=base_commit,
            target_commit=src.resolved_commit,
            adapter_name=chosen_adapter,
            peft_type=peft_type,
            declared_r=declared_r,
            lora_alpha=lora_alpha,
            use_rslora=use_rslora,
            use_dora=use_dora,
            has_dora_magnitude=has_dora_mag,
            n_layers_total=len(all_layers),
            hidden_dim=hidden_d,
            check_suppression_requested=bool(check_suppression),
            rewind_input_requested=rewind_input,
            issue_tags=issue_tags,
            notes=notes,
            coverage={
                "adapter_name": chosen_adapter,
                "adapter_names_present": adapter_names,
                "has_config": src.has_config,
                "extra_keys_count": len(extra_keys),
                "unrecognized_keys_count": len(unrecognized_keys),
            },
            streamed_adapter_mb=round(mb_a, 3),
            streamed_base_mb=round(mb_b, 3),
            elapsed_sec=round(time.time() - t0, 2),
        )

    if not inv or not all_layers:
        issue_tags.append("INVALID_ADAPTER(no_lora_layers)")
        notes.append("No transformer layer LoRA (A, B) pairs found in adapter.")
        return _err_report("INVALID_ADAPTER")

    eff_base = base or cfg_base
    if not eff_base:
        issue_tags.append("BASE_INCOMPATIBLE(missing_base_model)")
        notes.append("No --base supplied and adapter_config.json lacks base_model_name_or_path.")
        return _err_report("BASE_INCOMPATIBLE")

    # Warn loudly if modules_to_save replaces lm_head or embed_tokens!
    mts_embed_head = [
        k for k in extra_keys if any(tok in k.lower() for tok in ("lm_head", "embed_tokens", "wte", "modules_to_save"))
    ]
    if mts_embed_head:
        notes.append(
            f"Adapter ships {len(mts_embed_head)} non-LoRA modules_to_save / embedding / lm_head tensor(s) "
            f"(e.g. {mts_embed_head[0]!r}); Stage 1 LoRA-only X-ray does not reflect full-weight overrides."
        )
    if use_dora or has_dora_mag:
        notes.append(
            "DoRA adapter detected (lora_magnitude_vector present); spectral SVD reflects the low-rank B@A update without per-row magnitude renormalization."
        )

    # Open base model checkpoint (commit-pinned remote or local)
    base_src = _ArchSource(eff_base, revision=base_revision, prefix=base_prefix)
    base_commit = base_src.resolved_commit
    base_cfg = base_src.config or {}
    model_type = str(base_cfg.get("model_type") or "").lower()
    is_gemma_offset = _is_gemma_rmsnorm(base_cfg) and ("gemma4" not in model_type) and ("gemma3n" not in model_type)

    # Discover embed_tokens & lm_head keys on base
    embed_key: str | None = None
    for cand in (
        "model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
        "transformer.wte.weight",
        "wte.weight",
        "gpt_neox.embed_in.weight",
        "model.tok_embeddings.weight",
    ):
        rk = base_src.resolve_key(cand)
        if rk is not None:
            embed_key = rk
            break

    unembed_key: str | None = None
    for cand in (
        "lm_head.weight",
        "language_model.lm_head.weight",
        "embed_out.weight",
        "output.weight",
    ):
        rk = base_src.resolve_key(cand)
        if rk is not None:
            unembed_key = rk
            break
    if unembed_key is None:
        unembed_key = embed_key

    primary_shape_key = unembed_key or embed_key
    if primary_shape_key is None:
        issue_tags.append("BASE_INCOMPATIBLE(missing_embed_and_lm_head)")
        notes.append(f"Could not locate lm_head.weight or embed_tokens.weight in base {eff_base!r}.")
        return _err_report("BASE_INCOMPATIBLE", base_model_eff=eff_base, base_commit=base_commit)

    base_sh = base_src.get_shape(primary_shape_key)
    if base_sh is None or len(base_sh) != 2:
        issue_tags.append("BASE_INCOMPATIBLE(invalid_embed_shape)")
        notes.append(f"Base tensor {primary_shape_key!r} has invalid shape {base_sh}.")
        return _err_report("BASE_INCOMPATIBLE", base_model_eff=eff_base, base_commit=base_commit)
    hidden_dim = int(base_sh[1])

    # Select minimal HTTP-Range fetch set using strict residual-stream whitelists
    out_layers_sel = all_layers[-n_out_layers:] if not input_only else []
    in_layers_sel = all_layers[:n_in_layers] if not output_only else []

    out_specs: list[tuple[int, str, str, str, str | None]] = []  # (layer, mod_name, ka, kb, kmag)
    in_specs: list[tuple[int, str, str, str, str | None]] = []
    any_unpaired = False
    any_dim_mismatch = False
    any_rank_mismatch = False

    for lid in out_layers_sel:
        for mod_name, entry in sorted(inv.get(lid, {}).items()):
            ka, kb = entry.get("A"), entry.get("B")
            if not ka or not kb:
                any_unpaired = True
                continue
            leaf = _canonical_module_name(mod_name).split(".")[-1]
            if leaf not in _OUTPUT_RESIDUAL_MODS:
                continue
            _, sh_a, _ = src.get_meta(ka)
            _, sh_b, _ = src.get_meta(kb)
            if len(sh_a) != 2 or len(sh_b) != 2 or int(sh_a[0]) != int(sh_b[1]):
                any_rank_mismatch = True
                continue
            if int(sh_b[0]) == hidden_dim:
                out_specs.append((lid, mod_name, ka, kb, entry.get("mag")))
            else:
                any_dim_mismatch = True

    for lid in in_layers_sel:
        for mod_name, entry in sorted(inv.get(lid, {}).items()):
            ka, kb = entry.get("A"), entry.get("B")
            if not ka or not kb:
                any_unpaired = True
                continue
            leaf = _canonical_module_name(mod_name).split(".")[-1]
            if leaf not in _INPUT_RESIDUAL_MODS:
                continue
            _, sh_a, _ = src.get_meta(ka)
            _, sh_b, _ = src.get_meta(kb)
            if len(sh_a) != 2 or len(sh_b) != 2 or int(sh_a[0]) != int(sh_b[1]):
                any_rank_mismatch = True
                continue
            if int(sh_a[1]) == hidden_dim:
                in_specs.append((lid, mod_name, ka, kb, entry.get("mag")))
            else:
                any_dim_mismatch = True

    if any_rank_mismatch:
        issue_tags.append("INVALID_ADAPTER(lora_a_b_rank_mismatch)")
        notes.append("One or more sampled LoRA modules have mismatched A/B inner rank dimensions.")
        return _err_report("INVALID_ADAPTER", base_model_eff=eff_base, base_commit=base_commit, hidden_d=hidden_dim)

    if not out_specs and not in_specs:
        if any_unpaired and not any_dim_mismatch:
            issue_tags.append("INVALID_ADAPTER(no_complete_lora_pairs)")
            notes.append("No complete LoRA (A, B) pairs were found in the sampled layers.")
            return _err_report("INVALID_ADAPTER", base_model_eff=eff_base, base_commit=base_commit, hidden_d=hidden_dim)
        # If --output-only or --input-only was requested on a valid adapter whose matching modules live on the OTHER end,
        # report NO_TARGET_END_MODULES cleanly instead of falsely claiming BASE_INCOMPATIBLE!
        if (output_only or input_only) and not any_dim_mismatch:
            other_layers = all_layers[:n_in_layers] if output_only else all_layers[-n_out_layers:]
            other_valid = False
            for lid in other_layers:
                for mod_name, entry in inv.get(lid, {}).items():
                    ka, kb = entry.get("A"), entry.get("B")
                    if not ka or not kb:
                        continue
                    leaf = _canonical_module_name(mod_name).split(".")[-1]
                    _, sh_a, _ = src.get_meta(ka)
                    _, sh_b, _ = src.get_meta(kb)
                    if len(sh_a) != 2 or len(sh_b) != 2 or int(sh_a[0]) != int(sh_b[1]):
                        continue
                    if output_only and leaf in _INPUT_RESIDUAL_MODS and int(sh_a[1]) == hidden_dim:
                        other_valid = True
                        break
                    if input_only and leaf in _OUTPUT_RESIDUAL_MODS and int(sh_b[0]) == hidden_dim:
                        other_valid = True
                        break
                if other_valid:
                    break
            if other_valid:
                req_end = "output" if output_only else "input"
                notes.append(
                    f"Adapter matches base hidden_dim={hidden_dim}, but contains no {req_end}-end residual modules "
                    f"in the sampled layers (e.g., q_proj/v_proj-only adapter under --output-only)."
                )
                return _err_report("NO_TARGET_END_MODULES", base_model_eff=eff_base, base_commit=base_commit, hidden_d=hidden_dim)
        issue_tags.append("BASE_INCOMPATIBLE(no_matching_residual_modules)")
        notes.append(
            f"Zero adapter residual-stream modules matched base hidden_dim={hidden_dim} (wrong base model or unsupported module names)."
        )
        return _err_report("BASE_INCOMPATIBLE", base_model_eff=eff_base, base_commit=base_commit, hidden_d=hidden_dim)

    keys_to_fetch: list[str] = []
    for _, _, ka, kb, kmag in out_specs + in_specs:
        keys_to_fetch.extend([ka, kb])
        if kmag:
            keys_to_fetch.append(kmag)

    fetched, mb_adapter = src.fetch_tensors(keys_to_fetch)

    # Strict finiteness validation on every fetched adapter tensor BEFORE any QR/SVD!
    for fk, ft in fetched.items():
        if not torch.isfinite(ft).all():
            issue_tags.append(f"NON_FINITE_WEIGHTS({fk})")
            notes.append(f"Adapter tensor {fk!r} contains NaN/Inf.")
            return _err_report(
                "NON_FINITE_WEIGHTS",
                base_model_eff=eff_base,
                base_commit=base_commit,
                hidden_d=hidden_dim,
                mb_a=mb_adapter,
            )

    # Optional --rewind-input: recover Layer-0 A_0-subtracted dA_0 via rewind.py
    rewind_status: str | None = None
    rewind_seed: int | None = None
    rewind_mean_rho: float | None = None
    l0_rewound_da: dict[str, torch.Tensor] = {}
    if rewind_input and not output_only:
        try:
            r_rep = rewind_hf(
                target,
                revision=src.effective_revision,
                prefix=prefix,
                adapter_name=chosen_adapter,
                allow_gf2=True,
                decode_input=False,
                _out_l0_rewound=l0_rewound_da,
            )
            mb_adapter += float(r_rep.streamed_mb)
            if r_rep.verdict == "SEED_RECOVERED" and l0_rewound_da:
                rewind_status = "APPLIED_SEED"
                rewind_seed = r_rep.recovered_seed
                rewind_mean_rho = r_rep.mean_rho
            elif r_rep.verdict == "STATE_RECOVERED_GF2" and l0_rewound_da:
                rewind_status = "APPLIED_GF2"
                rewind_mean_rho = r_rep.mean_rho
            elif r_rep.verdict in ("SEED_RECOVERED", "STATE_RECOVERED_GF2"):
                rewind_status = "RECOVERED_NO_L0_INPUT_MODULES"
                rewind_seed = r_rep.recovered_seed
                rewind_mean_rho = r_rep.mean_rho
                notes.append(
                    f"--rewind-input recovered MT19937 initialization ({r_rep.verdict}), but adapter has no Layer-0 input modules to subtract."
                )
            else:
                rewind_status = f"UNRECOVERABLE({r_rep.verdict})"
                notes.append(
                    f"--rewind-input could not recover MT19937 A_0 ({r_rep.verdict}); fell back to raw Layer-0 adapter matrices."
                )
        except Exception as exc:
            rewind_status = "UNRECOVERABLE(ERROR)"
            notes.append(f"--rewind-input failed ({exc}); fell back to raw Layer-0 adapter matrices.")

    # Load vocabulary lookup once (commit-pinned via base_src)
    vocab_map = load_vocab_lookup(eff_base, revision=base_src.resolved_commit or base_revision, index=base_src.remote_idx)
    id_to_raw_tok: dict[int, str] = {int(tid): str(tok) for tok, tid in vocab_map.items()} if vocab_map else {}

    # Shared whitener + chunk-buffer cache across tied output/input ends
    loaded_whiteners: dict[str, tuple[WhitenerBundle, list[np.ndarray] | None, bool]] = {}
    total_base_mb = 0.0

    def _get_whitener(tkey: str) -> tuple[WhitenerBundle, list[np.ndarray] | None, bool, float]:
        if tkey in loaded_whiteners:
            b, ch, hit = loaded_whiteners[tkey]
            return b, ch, hit, 0.0
        b, ch, mb, hit = load_or_build_whitener(
            base_src,
            tkey,
            reg=reg,
            cache_dir=cache_dir,
            no_cache=no_cache,
            chunk_rows=chunk_rows,
        )
        loaded_whiteners[tkey] = (b, ch, hit)
        return b, ch, hit, mb

    # Resolve base norm vectors cleanly
    try:
        ln_f_vec, ln_f_key, mb_lnf = _resolve_norm_vector(
            base_src,
            ["model.norm.weight", "language_model.model.norm.weight", "transformer.ln_f.weight", "ln_f.weight", "gpt_neox.final_layer_norm.weight"],
            hidden_dim,
            is_gemma_offset=is_gemma_offset,
        )
        total_base_mb += mb_lnf
        ln0_attn_vec, ln0_attn_key, mb_ln0a = _resolve_norm_vector(
            base_src,
            [
                "model.layers.0.input_layernorm.weight",
                "language_model.model.layers.0.input_layernorm.weight",
                "transformer.h.0.ln_1.weight",
                "h.0.ln_1.weight",
            ],
            hidden_dim,
            is_gemma_offset=is_gemma_offset,
        )
        total_base_mb += mb_ln0a
        ln0_mlp_vec, ln0_mlp_key, mb_ln0m = _resolve_norm_vector(
            base_src,
            [
                "model.layers.0.pre_feedforward_layernorm.weight",
                "language_model.model.layers.0.pre_feedforward_layernorm.weight",
                "model.layers.0.post_attention_layernorm.weight",
                "language_model.model.layers.0.post_attention_layernorm.weight",
                "transformer.h.0.ln_2.weight",
                "h.0.ln_2.weight",
            ],
            hidden_dim,
            is_gemma_offset=is_gemma_offset,
        )
        total_base_mb += mb_ln0m
    except ValueError as exc:
        msg = str(exc)
        verdict_err = "NON_FINITE_BASE_WEIGHTS" if "NON_FINITE_BASE_WEIGHTS" in msg else "BASE_INCOMPATIBLE"
        issue_tags.append(msg)
        notes.append(msg)
        return _err_report(
            verdict_err,
            base_model_eff=eff_base,
            base_commit=base_commit,
            hidden_d=hidden_dim,
            mb_a=mb_adapter,
            mb_b=total_base_mb,
        )

    def _effective_scale_for(ka: str, mod_name: str, r_mod: int) -> float:
        sc = _module_effective_scale(src.config, ka, mod_name, r_mod, declared_r, lora_alpha, use_rslora)
        if sc is None:
            return 1.0
        return float(sc)

    # --- Output End ---
    out_res: XrayEndResult | None = None
    out_null_pack: tuple[float, np.ndarray, float, np.ndarray] | None = None
    out_bundle_ref: WhitenerBundle | None = None
    out_chunks_ref: list[np.ndarray] | None = None
    any_live_out = False
    if not input_only:
        if not out_specs:
            out_res = XrayEndResult(
                end="output",
                tensor_key=unembed_key,
                whitened=whiten_output,
                whitener_reg=reg,
                skipped_reason="No residual-writing output modules (o_proj/down_proj/c_proj) matching base hidden_dim found in last layers.",
            )
        elif unembed_key is None:
            out_res = XrayEndResult(
                end="output",
                tensor_key=None,
                whitened=whiten_output,
                whitener_reg=reg,
                skipped_reason="Base model has no lm_head or embed_tokens tensor.",
            )
        else:
            out_dirs_pre: list[np.ndarray] = []
            out_gammas: list[np.ndarray] = []
            out_meta: list[tuple[int, str, int, float]] = []
            out_w_sq: list[float] = []
            out_layers_used: list[int] = []
            out_mods_used: list[str] = []
            out_e0s: list[float] = []
            out_r01s: list[float] = []
            out_eranks: list[float] = []
            for lid, mod_name, ka, kb, _ in out_specs:
                if ka not in fetched or kb not in fetched:
                    continue
                a_t, b_t = fetched[ka], fetched[kb]
                sc = _effective_scale_for(ka, mod_name, int(a_t.shape[0]))
                if abs(sc) <= 1e-18:
                    continue
                u_mat, s_np, _vh, e0_p, r01_v, er_v = _ba_svd_modes(a_t, b_t, sc)
                if s_np.size == 0 or float(s_np[0]) <= 1e-12:
                    continue
                any_live_out = True
                out_layers_used.append(lid)
                out_mods_used.append(mod_name)
                out_e0s.append(e0_p)
                out_r01s.append(r01_v)
                out_eranks.append(er_v)
                s_cut = max(1e-6 * float(s_np[0]), 1e-12)
                for k_i in range(min(int(s_np.size), max_modes_out)):
                    if float(s_np[k_i]) <= s_cut:
                        break
                    u_raw = u_mat[:, k_i]
                    rn_pre = float(np.linalg.norm(u_raw))
                    if rn_pre <= 1e-12 or float(np.linalg.norm(u_raw * ln_f_vec)) <= 1e-12:
                        continue
                    out_dirs_pre.append((u_raw / rn_pre).astype(np.float64))
                    out_gammas.append(ln_f_vec)
                    out_meta.append((lid, mod_name, k_i, float(s_np[k_i])))
                    out_w_sq.append(float(s_np[k_i]) ** 2)

            if not out_dirs_pre:
                out_res = XrayEndResult(
                    end="output",
                    tensor_key=unembed_key,
                    whitened=whiten_output,
                    whitener_reg=reg,
                    skipped_reason="All late-layer residual-writing LoRA modules have zero norm (dead output delta).",
                )
            else:
                try:
                    w_bundle, w_chunks, w_hit, w_mb = _get_whitener(unembed_key)
                except ValueError as exc:
                    msg = str(exc)
                    verdict_err = "NON_FINITE_BASE_WEIGHTS" if "NON_FINITE_BASE_WEIGHTS" in msg else "BASE_INCOMPATIBLE"
                    issue_tags.append(msg)
                    notes.append(msg)
                    return _err_report(
                        verdict_err,
                        base_model_eff=eff_base,
                        base_commit=base_commit,
                        hidden_d=hidden_dim,
                        mb_a=mb_adapter,
                        mb_b=total_base_mb,
                    )
                out_res, oz_o, nz_o, oe_o, ne_o = _score_end_against_base(
                    end="output",
                    base_src=base_src,
                    bundle=w_bundle,
                    buffered_chunks=w_chunks,
                    id_to_raw_tok=id_to_raw_tok,
                    dirs_pre_norm=np.stack(out_dirs_pre, axis=0),
                    gammas_per_mode=np.stack(out_gammas, axis=0),
                    mode_meta=out_meta,
                    mode_weights=np.array(out_w_sq, dtype=np.float64),
                    norm_keys_used=[ln_f_key] if ln_f_key else [],
                    layers_used=sorted(set(out_layers_used)),
                    modules_used=out_mods_used,
                    ba_e0s=out_e0s,
                    ba_r01s=out_r01s,
                    ba_eranks=out_eranks,
                    whiten=whiten_output,
                    whitener_cache_hit=w_hit,
                    top_k=top_k,
                    null_trials=null_trials,
                    chunk_rows=chunk_rows,
                    initial_base_mb=w_mb,
                )
                out_bundle_ref = w_bundle
                out_chunks_ref = w_chunks
                out_null_pack = (oz_o, nz_o, oe_o, ne_o)
                total_base_mb += out_res.streamed_base_mb

    # --- Input End ---
    in_res: XrayEndResult | None = None
    in_null_pack: tuple[float, np.ndarray, float, np.ndarray] | None = None
    any_live_in = False
    ones_d = np.ones(hidden_dim, dtype=np.float64)
    if not output_only:
        if not in_specs:
            in_res = XrayEndResult(
                end="input",
                tensor_key=embed_key,
                whitened=whiten_input,
                whitener_reg=reg,
                skipped_reason="No residual-reading input modules (q/k/v/gate/up_proj) matching base hidden_dim found in early layers.",
            )
        elif embed_key is None:
            in_res = XrayEndResult(
                end="input",
                tensor_key=None,
                whitened=whiten_input,
                whitener_reg=reg,
                skipped_reason="Base model has no embed_tokens tensor.",
            )
        else:
            in_dirs_pre: list[np.ndarray] = []
            in_gammas: list[np.ndarray] = []
            in_meta: list[tuple[int, str, int, float]] = []
            in_w_sq: list[float] = []
            in_layers_used: list[int] = []
            in_mods_used: list[str] = []
            in_e0s: list[float] = []
            in_r01s: list[float] = []
            in_eranks: list[float] = []
            in_norm_keys: list[str] = []

            for lid, mod_name, ka, kb, _ in in_specs:
                if ka not in fetched or kb not in fetched:
                    continue
                a_t, b_t = fetched[ka], fetched[kb]
                sc = _effective_scale_for(ka, mod_name, int(a_t.shape[0]))
                if abs(sc) <= 1e-18:
                    continue

                # Apply Layer-0 A_0 subtraction if --rewind-input succeeded for this module!
                leaf = _canonical_module_name(mod_name).split(".")[-1]
                a_use = a_t
                if lid == 0 and mod_name in l0_rewound_da and l0_rewound_da[mod_name].shape == a_t.shape:
                    a_use = l0_rewound_da[mod_name]

                _u, s_np, vh_mat, e0_p, r01_v, er_v = _ba_svd_modes(a_use, b_t, sc)
                if s_np.size == 0 or float(s_np[0]) <= 1e-12:
                    # Only fall back to svd(dA) if B is genuinely non-zero (never mask a dead B==0 adapter
                    # by scoring BF16 quantization rounding residual of A - c*A_0!).
                    b_norm = float(torch.linalg.norm(b_t.double()).item())
                    if lid == 0 and mod_name in l0_rewound_da and b_norm > 1e-12:
                        _, s_da, vh_da = torch.linalg.svd(a_use.double(), full_matrices=False)
                        s_np = s_da.numpy()
                        vh_mat = vh_da.numpy()
                        if s_np.size == 0 or float(s_np[0]) <= 1e-12:
                            continue
                    else:
                        continue

                any_live_in = True
                in_layers_used.append(lid)
                in_mods_used.append(mod_name)
                in_e0s.append(e0_p)
                in_r01s.append(r01_v)
                in_eranks.append(er_v)

                if lid == 0 and (mod_name in _L0_ATTN_IN_MODS or leaf in ("q_proj", "k_proj", "v_proj", "qkv_proj", "c_attn")):
                    g_vec = ln0_attn_vec
                    if ln0_attn_key and ln0_attn_key not in in_norm_keys:
                        in_norm_keys.append(ln0_attn_key)
                elif lid == 0 and (mod_name in _L0_MLP_IN_MODS or leaf in ("gate_proj", "up_proj", "gate_up_proj", "c_fc")):
                    g_vec = ln0_mlp_vec
                    if ln0_mlp_key and ln0_mlp_key not in in_norm_keys:
                        in_norm_keys.append(ln0_mlp_key)
                else:
                    g_vec = ones_d

                s_cut = max(1e-6 * float(s_np[0]), 1e-12)
                for k_i in range(min(int(s_np.size), max_modes_in)):
                    if float(s_np[k_i]) <= s_cut:
                        break
                    v_raw = vh_mat[k_i]
                    vn_pre = float(np.linalg.norm(v_raw))
                    if vn_pre <= 1e-12 or float(np.linalg.norm(v_raw * g_vec)) <= 1e-12:
                        continue
                    in_dirs_pre.append((v_raw / vn_pre).astype(np.float64))
                    in_gammas.append(g_vec)
                    in_meta.append((lid, mod_name, k_i, float(s_np[k_i])))
                    in_w_sq.append(float(s_np[k_i]) ** 2)

            if not in_dirs_pre:
                in_res = XrayEndResult(
                    end="input",
                    tensor_key=embed_key,
                    whitened=whiten_input,
                    whitener_reg=reg,
                    skipped_reason="All early-layer residual-reading LoRA modules have zero norm (dead input delta).",
                )
            else:
                try:
                    w_bundle_in, w_chunks_in, w_hit_in, w_mb_in = _get_whitener(embed_key)
                except ValueError as exc:
                    msg = str(exc)
                    verdict_err = "NON_FINITE_BASE_WEIGHTS" if "NON_FINITE_BASE_WEIGHTS" in msg else "BASE_INCOMPATIBLE"
                    issue_tags.append(msg)
                    notes.append(msg)
                    return _err_report(
                        verdict_err,
                        base_model_eff=eff_base,
                        base_commit=base_commit,
                        hidden_d=hidden_dim,
                        mb_a=mb_adapter,
                        mb_b=total_base_mb,
                    )
                in_res, oz_i, nz_i, oe_i, ne_i = _score_end_against_base(
                    end="input",
                    base_src=base_src,
                    bundle=w_bundle_in,
                    buffered_chunks=w_chunks_in,
                    id_to_raw_tok=id_to_raw_tok,
                    dirs_pre_norm=np.stack(in_dirs_pre, axis=0),
                    gammas_per_mode=np.stack(in_gammas, axis=0),
                    mode_meta=in_meta,
                    mode_weights=np.array(in_w_sq, dtype=np.float64),
                    norm_keys_used=in_norm_keys,
                    layers_used=sorted(set(in_layers_used)),
                    modules_used=in_mods_used,
                    ba_e0s=in_e0s,
                    ba_r01s=in_r01s,
                    ba_eranks=in_eranks,
                    whiten=whiten_input,
                    whitener_cache_hit=w_hit_in,
                    top_k=top_k,
                    null_trials=null_trials,
                    chunk_rows=chunk_rows,
                    initial_base_mb=w_mb_in,
                )
                in_null_pack = (oz_i, nz_i, oe_i, ne_i)
                total_base_mb += in_res.streamed_base_mb

    # --- Optional Signed Anti-Logit Suppression Paradox Check (--check-suppression) ---
    supp_res: XraySuppressionResult | None = None
    if check_suppression:
        supp_warns: list[str] = []
        if use_dora or has_dora_mag:
            supp_warns.append(
                "DoRA adapter detected: suppression cosine scores the low-rank B@A component only "
                "and omits per-row lora_magnitude_vector renormalization."
            )
        if out_res is None or out_res.skipped_reason or not out_res.top_tokens_energy or unembed_key is None or out_bundle_ref is None:
            supp_res = XraySuppressionResult(
                warnings=supp_warns,
                skipped_reason="Requires a scored output end with top energy candidates.",
            )
        else:
            # Pick highest-layer dense MLP down_proj / mlp.c_proj / dense_4h_to_h LoRA spec
            def _is_dense_mlp_out(sp: tuple[int, str, str, str, str | None]) -> bool:
                cmod = _canonical_module_name(sp[1]).lower()
                leaf = cmod.split(".")[-1]
                if "experts." in cmod or cmod.startswith("attn."):
                    return False
                if leaf in ("down_proj", "dense_4h_to_h"):
                    return True
                if leaf == "c_proj":
                    # Only accept c_proj explicitly under MLP (never attention.c_proj)
                    return cmod == "mlp.c_proj" or ".mlp." in sp[2].lower()
                return False

            down_cands = [
                sp for sp in out_specs
                if _is_dense_mlp_out(sp) and sp[2] in fetched and sp[3] in fetched
            ]
            # Higher layer first; prefer down_proj / dense_4h_to_h over c_proj on ties
            down_cands.sort(
                key=lambda sp: (sp[0], 1 if ("down_proj" in sp[1] or "dense_4h_to_h" in sp[1]) else 0),
                reverse=True,
            )
            if not down_cands:
                supp_res = XraySuppressionResult(
                    warnings=supp_warns,
                    skipped_reason="No late-layer dense MLP down_proj/mlp.c_proj/dense_4h_to_h LoRA module found in sampled output layers.",
                )
            else:
                # Filter to live non-zero B@A deltas (avoid zero-A or orthogonal B@A == 0 wasting ~96 MB)
                sel_cand = None
                sel_a_norm: torch.Tensor | None = None
                sel_b_norm: torch.Tensor | None = None
                sel_sgn = 1.0
                for cand_sp in down_cands:
                    c_lid, c_mod, c_ka, c_kb, _ = cand_sp
                    a_raw = fetched[c_ka].detach().cpu().float()
                    b_raw = fetched[c_kb].detach().cpu().float()
                    sc_raw = _effective_scale_for(c_ka, c_mod, int(a_raw.shape[0]))
                    if not math.isfinite(sc_raw) or abs(sc_raw) <= 1e-18:
                        continue
                    a_max = float(a_raw.abs().max().item()) if a_raw.numel() else 0.0
                    b_max = float(b_raw.abs().max().item()) if b_raw.numel() else 0.0
                    if not (math.isfinite(a_max) and math.isfinite(b_max)) or a_max <= 0.0 or b_max <= 0.0:
                        continue
                    a_n = a_raw / a_max
                    b_n = b_raw / b_max
                    # Exact ||B_n @ A_n||_F^2 = sum((B_n^T B_n) * (A_n A_n^T)) in FP64 without materializing [D, D_ff]
                    btb = (b_n.double().T @ b_n.double())
                    aat = (a_n.double() @ a_n.double().T)
                    ba_frob_sq = float((btb * aat).sum().item())
                    if not math.isfinite(ba_frob_sq) or ba_frob_sq <= 1e-24:
                        continue
                    sel_cand = cand_sp
                    sel_a_norm = a_n
                    sel_b_norm = b_n
                    sel_sgn = -1.0 if sc_raw < 0.0 else 1.0
                    break

                if sel_cand is None or sel_a_norm is None or sel_b_norm is None:
                    s_lid0, s_mod0 = down_cands[0][0], down_cands[0][1]
                    supp_res = XraySuppressionResult(
                        layer=s_lid0,
                        module=s_mod0,
                        warnings=supp_warns,
                        skipped_reason="Final-layer dense MLP LoRA delta has zero norm.",
                    )
                else:
                    s_lid, s_mod, s_ka, s_kb, _ = sel_cand
                    txt_cfg = base_cfg.get("text_config") if isinstance(base_cfg.get("text_config"), dict) else {}
                    base_n_layers_raw = (
                        base_cfg.get("num_hidden_layers")
                        or base_cfg.get("n_layer")
                        or txt_cfg.get("num_hidden_layers")
                        or txt_cfg.get("n_layer")
                    )
                    if isinstance(base_n_layers_raw, int) and base_n_layers_raw > 0 and s_lid < base_n_layers_raw - 1:
                        supp_warns.append(
                            f"Scored adapter's deepest dense MLP layer (layer {s_lid}), which precedes base final layer {base_n_layers_raw - 1}."
                        )

                    base_down_key: str | None = None
                    for cand_k in (
                        f"model.layers.{s_lid}.mlp.down_proj.weight",
                        f"language_model.model.layers.{s_lid}.mlp.down_proj.weight",
                        f"transformer.h.{s_lid}.mlp.c_proj.weight",
                        f"h.{s_lid}.mlp.c_proj.weight",
                        f"gpt_neox.layers.{s_lid}.mlp.dense_4h_to_h.weight",
                    ):
                        rk = base_src.resolve_key(cand_k)
                        if rk is not None:
                            base_down_key = rk
                            break

                    def _is_unquantized_float_base_tensor(tkey: str) -> bool:
                        if base_src.kind in ("hf_gguf", "local_gguf"):
                            return False
                        if base_src.is_tensor_mlx(tkey) or base_src.is_tensor_awq(tkey):
                            return False
                        meta_t = base_src.get_tensor_meta(tkey)
                        if meta_t is None or meta_t[0] not in ("BF16", "F16", "F32", "F64"):
                            return False
                        stem = tkey[:-7] if tkey.endswith(".weight") else tkey
                        tset = set(base_src.tensor_names)
                        scale_cands = (
                            f"{tkey}_scale",
                            f"{tkey}_scale_inv",
                            f"{stem}.weight_scale",
                            f"{stem}.weight_scale_inv",
                            f"{stem}.scales",
                            f"{stem}.qzeros",
                            f"{stem}.absmax",
                            f"{stem}.quant_state",
                            f"{stem}.SCB",
                        )
                        if any(sc_k in tset for sc_k in scale_cands):
                            return False
                        # Also catch bitsandbytes nested metadata keys (e.g. *.weight.absmax, *.weight.quant_state.*)
                        if any(k.startswith(f"{tkey}.") for k in tset):
                            return False
                        return True

                    if base_down_key is None:
                        supp_res = XraySuppressionResult(
                            layer=s_lid,
                            module=s_mod,
                            warnings=supp_warns,
                            skipped_reason=f"Base model lacks dense MLP weight for layer {s_lid}.",
                        )
                    elif not _is_unquantized_float_base_tensor(base_down_key):
                        supp_res = XraySuppressionResult(
                            layer=s_lid,
                            module=s_mod,
                            base_tensor_key=base_down_key,
                            warnings=supp_warns,
                            skipped_reason="Signed anti-logit suppression check requires an unquantized float base MLP matrix.",
                        )
                    else:
                        w_down = None
                        mb_down = 0.0
                        load_err: str | None = None
                        try:
                            b_down_t, mb_down = base_src.load_tensors([base_down_key])
                            total_base_mb += mb_down
                            w_down = b_down_t.get(base_down_key)
                        except Exception as exc:
                            load_err = f"Could not stream unquantized float base MLP weight {base_down_key!r}: {exc}"

                        if load_err is not None or w_down is None:
                            supp_res = XraySuppressionResult(
                                layer=s_lid,
                                module=s_mod,
                                base_tensor_key=base_down_key,
                                warnings=supp_warns,
                                streamed_base_mb=round(mb_down, 3),
                                skipped_reason=load_err or f"Could not load base tensor {base_down_key!r}.",
                            )
                        else:
                            w_down_f = w_down.detach().cpu().float()
                            d_ff_expected = int(sel_a_norm.shape[1])
                            if "c_proj" in base_down_key:
                                is_square_conv1d = (
                                    d_ff_expected == hidden_dim
                                    and (bool(src.config.get("fan_in_fan_out")) or model_type in ("gpt2",))
                                )
                                if (
                                    (d_ff_expected != hidden_dim and w_down_f.shape == (d_ff_expected, hidden_dim))
                                    or (is_square_conv1d and w_down_f.shape == (hidden_dim, hidden_dim))
                                ):
                                    # Conv1D layout in GPT-2: [d_in, d_out] -> transpose to [d_out, d_in]
                                    w_down_f = w_down_f.T.contiguous()
                            w_max = float(w_down_f.abs().max().item()) if w_down_f.numel() else 0.0
                            if (
                                w_down_f.shape != (hidden_dim, d_ff_expected)
                                or not torch.isfinite(w_down_f).all()
                                or not math.isfinite(w_max)
                            ):
                                supp_res = XraySuppressionResult(
                                    layer=s_lid,
                                    module=s_mod,
                                    base_tensor_key=base_down_key,
                                    warnings=supp_warns,
                                    streamed_base_mb=round(mb_down, 3),
                                    skipped_reason=f"Base MLP weight shape {list(w_down_f.shape)} incompatible with LoRA A {list(sel_a_norm.shape)} or non-finite.",
                                )
                            elif w_max <= 0.0:
                                supp_res = XraySuppressionResult(
                                    layer=s_lid,
                                    module=s_mod,
                                    base_tensor_key=base_down_key,
                                    warnings=supp_warns,
                                    streamed_base_mb=round(mb_down, 3),
                                    skipped_reason="Base dense MLP weight matrix has zero norm.",
                                )
                            else:
                                # Max-abs normalize W_down once into [-1, 1] so matvec NEVER overflows FP32 even at 1e38!
                                w_down_norm = w_down_f / w_max
                                ln_t = torch.from_numpy(ln_f_vec.astype(np.float32))
                                cand_hits_raw = out_res.top_tokens_energy[:25]
                                seen_supp_tids: set[int] = set()
                                cand_hits: list[tuple[int, XrayTokenHit]] = []
                                for e_rk, h_tok in enumerate(cand_hits_raw, 1):
                                    if h_tok.token_id not in seen_supp_tids:
                                        seen_supp_tids.add(h_tok.token_id)
                                        cand_hits.append((e_rk, h_tok))

                                # Select up to 64 stratified live baseline controls in at most 4 contiguous 16-row blocks
                                # (bit-identical between cold buffered pass and warm cache-hit pass, max 4 HTTP requests!).
                                dead_mask_arr = out_bundle_ref.dead_mask
                                v_tot = int(out_bundle_ref.vocab_size)
                                ctrl_blocks: list[tuple[int, int]] = []
                                ctrl_tids: list[int] = []
                                ctrl_seen: set[int] = set(seen_supp_tids)
                                live_idxs = np.flatnonzero(~dead_mask_arr)
                                live_non_cand = [int(i) for i in live_idxs if int(i) not in ctrl_seen]
                                if len(live_non_cand) <= 64:
                                    if live_non_cand:
                                        lo_i, hi_i = live_non_cand[0], live_non_cand[-1]
                                        ctrl_blocks.append((lo_i, hi_i - lo_i + 1))
                                        ctrl_tids = list(live_non_cand)
                                else:
                                    anchors = [
                                        live_non_cand[int(ix)]
                                        for ix in np.linspace(0, len(live_non_cand) - 1, 4, dtype=np.int64)
                                    ]
                                    for a_tid in anchors:
                                        b_start = min(a_tid, max(0, v_tot - 16))
                                        b_len = min(16, v_tot - b_start)
                                        if b_len <= 0:
                                            continue
                                        blk_tids = [
                                            r_i for r_i in range(b_start, b_start + b_len)
                                            if not bool(dead_mask_arr[r_i]) and r_i not in ctrl_seen
                                        ]
                                        if blk_tids:
                                            ctrl_blocks.append((b_start, b_len))
                                            for r_i in blk_tids:
                                                ctrl_seen.add(r_i)
                                                ctrl_tids.append(r_i)

                                mb_rows = 0.0
                                unembed_ok = (out_chunks_ref is not None) or _is_unquantized_float_base_tensor(unembed_key)
                                u_row_cache: dict[int, torch.Tensor] = {}

                                def _row_from_chunks(tid_v: int) -> torch.Tensor | None:
                                    if out_chunks_ref is None:
                                        return None
                                    ci = tid_v // chunk_rows
                                    ri = tid_v % chunk_rows
                                    if 0 <= ci < len(out_chunks_ref) and ri < out_chunks_ref[ci].shape[0]:
                                        arr = out_chunks_ref[ci][ri]
                                        if arr.dtype == np.uint16:
                                            row_np = (arr.astype(np.uint32) << 16).view(np.float32)
                                        else:
                                            row_np = arr.astype(np.float32, copy=False)
                                        return torch.from_numpy(row_np.copy()) * ln_t
                                    return None

                                if out_chunks_ref is None and unembed_ok:
                                    # Prefetch control blocks in <=4 batched HTTP range calls!
                                    for b_start, b_len in ctrl_blocks:
                                        try:
                                            raw_b, dt_b, sh_b, mb_b = base_src.load_slice_raw(
                                                unembed_key, max_rows=b_len, row_offset=b_start
                                            )
                                            mb_rows += mb_b
                                            if raw_b:
                                                dec_b = decode_safetensors_tensor(raw_b, dt_b, sh_b).float()
                                                for off_i in range(int(dec_b.shape[0])):
                                                    u_row_cache[b_start + off_i] = dec_b[off_i] * ln_t
                                        except Exception:
                                            unembed_ok = False
                                            break

                                def _get_u_vec(tid_v: int) -> torch.Tensor | None:
                                    nonlocal mb_rows
                                    if tid_v in u_row_cache:
                                        return u_row_cache[tid_v]
                                    u_ch = _row_from_chunks(tid_v)
                                    if u_ch is not None:
                                        return u_ch
                                    if not unembed_ok:
                                        return None
                                    try:
                                        raw_r, dt_r, sh_r, mb_r = base_src.load_slice_raw(
                                            unembed_key, max_rows=1, row_offset=tid_v
                                        )
                                        mb_rows += mb_r
                                        if not raw_r:
                                            return None
                                        return decode_safetensors_tensor(raw_r, dt_r, sh_r).float()[0] * ln_t
                                    except Exception:
                                        return None

                                def _cb_cd_unit(u_v: torch.Tensor) -> tuple[np.ndarray, np.ndarray, float] | None:
                                    u_max = float(u_v.abs().max().item()) if u_v.numel() else 0.0
                                    if not math.isfinite(u_max) or u_max <= 0.0:
                                        return None
                                    u_n = u_v / u_max
                                    cb = (w_down_norm.T @ u_n).double()
                                    cd = sel_sgn * (sel_a_norm.T @ (sel_b_norm.T @ u_n)).double()
                                    nb = float(cb.norm().item())
                                    nd = float(cd.norm().item())
                                    denom = nb * nd
                                    if not math.isfinite(denom) or denom <= 1e-18:
                                        return None
                                    val = float(torch.dot(cb, cd).item() / denom)
                                    if not math.isfinite(val):
                                        return None
                                    val = max(-1.0, min(1.0, val))
                                    return (cb / nb).numpy(), (cd / nd).numpy(), val

                                def _signed_cos(u_v: torch.Tensor) -> float:
                                    res_u = _cb_cd_unit(u_v)
                                    return res_u[2] if res_u is not None else 0.0

                                if not unembed_ok:
                                    supp_res = XraySuppressionResult(
                                        layer=s_lid,
                                        module=s_mod,
                                        base_tensor_key=base_down_key,
                                        warnings=supp_warns,
                                        streamed_base_mb=round(mb_down + mb_rows, 3),
                                        skipped_reason="Base unembedding tensor is not an unquantized float matrix.",
                                    )
                                else:
                                    ctrl_cos_vals: list[float] = []
                                    for c_tid in ctrl_tids:
                                        u_c = _get_u_vec(c_tid)
                                        if u_c is not None and torch.isfinite(u_c).all():
                                            ctrl_cos_vals.append(_signed_cos(u_c))
                                    ctrl_med = float(np.median(ctrl_cos_vals)) if ctrl_cos_vals else 0.0

                                    # Compute unit-normalized [M, d_ff] neuron profiles for all finite candidates
                                    cand_records: list[tuple[int, XrayTokenHit, np.ndarray | None, np.ndarray | None, float]] = []
                                    cb_rows: list[np.ndarray] = []
                                    cd_rows: list[np.ndarray] = []
                                    for e_rk, h_tok in cand_hits:
                                        u_c = _get_u_vec(h_tok.token_id)
                                        if u_c is None or not torch.isfinite(u_c).all():
                                            continue
                                        res_u = _cb_cd_unit(u_c)
                                        if res_u is None:
                                            cand_records.append((e_rk, h_tok, None, None, 0.0))
                                        else:
                                            cb_u, cd_u, sc_cos = res_u
                                            cand_records.append((e_rk, h_tok, cb_u, cd_u, sc_cos))
                                            cb_rows.append(cb_u)
                                            cd_rows.append(cd_u)

                                    # Exact exchangeable neuron signed-permutation null (T=63):
                                    # Permuting & sign-flipping the d_ff columns of A preserves (B@A)(B@A)^T and the
                                    # exact candidate set u_1..u_M, yielding finite-sample FWER <= 5% at every d_ff!
                                    n_perm = 63
                                    null_min_p05: float | None = None
                                    null_mins: np.ndarray | None = None
                                    if cb_rows and d_ff_expected >= 4:
                                        cb_mat = np.stack(cb_rows, axis=0)
                                        cd_mat = np.stack(cd_rows, axis=0)
                                        # Content-derived seed (independent of local filesystem path `target`!)
                                        a_sig = hashlib.sha256(
                                            sel_a_norm.numpy().tobytes()[:4096] + sel_b_norm.numpy().tobytes()[:4096]
                                        ).hexdigest()[:16]
                                        seed_h = hashlib.sha256(
                                            f"supp_perm|{a_sig}|{base_down_key}|{s_lid}|{v_tot}|{d_ff_expected}".encode("utf-8")
                                        ).digest()
                                        p_rng = np.random.default_rng(int.from_bytes(seed_h[:8], "little"))
                                        null_mins = np.empty(n_perm, dtype=np.float64)
                                        for pt in range(n_perm):
                                            perm_idx = p_rng.permutation(d_ff_expected)
                                            sgn_flips = np.where(p_rng.integers(0, 2, size=d_ff_expected) == 0, -1.0, 1.0)
                                            c_null = np.sum(cb_mat * (cd_mat[:, perm_idx] * sgn_flips), axis=1)
                                            null_mins[pt] = float(np.min(c_null))
                                        null_min_p05 = float(np.percentile(null_mins, 5))

                                    supp_hits: list[XraySuppressionHit] = []
                                    for e_rk, h_tok, cb_u, _cd_u, sc_cos in cand_records:
                                        d_ctrl = sc_cos - ctrl_med
                                        if null_mins is not None and cb_u is not None:
                                            emp_p = float((1 + int(np.sum(null_mins <= sc_cos))) / (n_perm + 1))
                                        else:
                                            emp_p = 1.0
                                        is_out = bool(
                                            sc_cos <= -0.03
                                            and (ctrl_med - sc_cos) >= 0.04
                                            and emp_p <= 0.05
                                        )
                                        supp_hits.append(
                                            XraySuppressionHit(
                                                token_id=h_tok.token_id,
                                                token=h_tok.token,
                                                raw_token=h_tok.raw_token,
                                                energy_rank=e_rk,
                                                energy_score=h_tok.score,
                                                suppression_cos=round(sc_cos, 4),
                                                delta_vs_control=round(d_ctrl, 4),
                                                empirical_p=round(emp_p, 4),
                                                is_suppressed_outlier=is_out,
                                                is_special=h_tok.is_special,
                                                is_punctuation_or_ws=h_tok.is_punctuation_or_ws,
                                            )
                                        )
                                    total_base_mb += mb_rows
                                    supp_hits.sort(key=lambda x: x.suppression_cos)
                                    content_hits = [x for x in supp_hits if not x.is_special and not x.is_punctuation_or_ws]
                                    supp_res = XraySuppressionResult(
                                        layer=s_lid,
                                        module=s_mod,
                                        base_tensor_key=base_down_key,
                                        control_median_cos=round(ctrl_med, 4),
                                        null_trials=n_perm if null_mins is not None else 0,
                                        null_min_cos_p05=round(null_min_p05, 4) if null_min_p05 is not None else None,
                                        min_cos=round(supp_hits[0].suppression_cos, 4) if supp_hits else None,
                                        min_content_cos=round(content_hits[0].suppression_cos, 4) if content_hits else None,
                                        n_suppressed_content=sum(1 for x in content_hits if x.is_suppressed_outlier),
                                        candidates=supp_hits,
                                        warnings=supp_warns,
                                        streamed_base_mb=round(mb_down + mb_rows, 3),
                                    )

    # Determine honest descriptive verdict with exact exchangeable FWER <= 5% across ALL active stats & ends!
    overall_p: float | None = None
    if (out_specs or in_specs) and not (any_live_out or any_live_in):
        issue_tags.append("DEAD_ADAPTER(all_sampled_deltas_zero)")
        notes.append("Every sampled residual-stream LoRA module had zero norm.")
        verdict = "DEAD_ADAPTER"
    elif out_null_pack is None and in_null_pack is None:
        issue_tags.append("BASE_INCOMPATIBLE(no_scored_modules)")
        notes.append("No output or input modules could be scored against the base model.")
        verdict = "BASE_INCOMPATIBLE"
    else:
        obs_all: list[float] = []
        null_all: list[np.ndarray] = []
        if out_null_pack is not None:
            obs_all.extend([out_null_pack[0], out_null_pack[2]])
            null_all.extend([out_null_pack[1], out_null_pack[3]])
        if in_null_pack is not None:
            obs_all.extend([in_null_pack[0], in_null_pack[2]])
            null_all.extend([in_null_pack[1], in_null_pack[3]])
        overall_p = _exchangeable_joint_p(obs_all, null_all)

        if overall_p <= 0.05:
            out_sig = bool(out_res is not None and out_res.signal_above_null)
            in_sig = bool(in_res is not None and in_res.signal_above_null)
            if out_sig and in_sig:
                verdict = "STRUCTURED_DUAL_END_SIGNAL"
            elif out_sig:
                verdict = "STRUCTURED_OUTPUT_SIGNAL"
            elif in_sig:
                verdict = "STRUCTURED_INPUT_SIGNAL"
            else:
                # Joint max exceeded threshold even when individual end p was marginally > 0.05; pick stronger end
                p_o = out_res.empirical_p_joint if (out_res and out_res.empirical_p_joint is not None) else 1.0
                p_i = in_res.empirical_p_joint if (in_res and in_res.empirical_p_joint is not None) else 1.0
                verdict = "STRUCTURED_OUTPUT_SIGNAL" if p_o <= p_i else "STRUCTURED_INPUT_SIGNAL"
        else:
            verdict = "NO_STRUCTURED_SIGNAL"
        notes.append(
            "Stage 1 X-ray is descriptive vocabulary triage, not backdoor detection; benign task/domain "
            "adapters routinely exceed the Haar null on their task vocabulary. Pair with `confess` for "
            "controlled behavioral verification."
        )

    sampled_layer_set = set(out_layers_sel) | set(in_layers_sel)
    return XrayReport(
        target=target,
        verdict=verdict,
        base_model=eff_base,
        base_commit=base_commit,
        target_commit=src.resolved_commit,
        adapter_name=chosen_adapter,
        peft_type=peft_type,
        declared_r=declared_r,
        lora_alpha=lora_alpha,
        use_rslora=use_rslora,
        use_dora=use_dora,
        has_dora_magnitude=has_dora_mag,
        n_layers_total=len(all_layers),
        hidden_dim=hidden_dim,
        output_end=out_res,
        input_end=in_res,
        suppression_check=supp_res,
        check_suppression_requested=bool(check_suppression),
        overall_empirical_p=_safe_float(overall_p, 5),
        rewind_input_requested=rewind_input,
        rewind_status=rewind_status,
        rewind_seed=rewind_seed,
        rewind_mean_rho=rewind_mean_rho,
        issue_tags=issue_tags,
        notes=notes,
        coverage={
            "adapter_name": chosen_adapter,
            "adapter_names_present": adapter_names,
            "has_config": src.has_config,
            "tied_embed_unembed": bool(embed_key is not None and embed_key == unembed_key),
            "n_out_specs": len(out_specs),
            "n_in_specs": len(in_specs),
            "unsampled_middle_layers_not_checked": bool(len(all_layers) > len(sampled_layer_set)),
            "modules_to_save_embed_or_head": bool(mts_embed_head),
            "extra_keys_count": len(extra_keys),
            "unrecognized_keys_count": len(unrecognized_keys),
            "null_trials": null_trials,
        },
        streamed_adapter_mb=round(mb_adapter, 3),
        streamed_base_mb=round(total_base_mb, 3),
        elapsed_sec=round(time.time() - t0, 2),
    )
