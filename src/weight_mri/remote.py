"""Zero-download Hugging Face HTTP Range and local quantized tensor loading.

Supports:
- Sharded and single-file ``.safetensors`` (BF16/F16/F32/F64)
- MLX affine-quantized ``.safetensors`` (2/4/8-bit ``U32`` + ``scales`` + ``biases``)
- Remote and local ``.gguf`` binaries (``F32``, ``F16``, ``BF16``, ``Q8_0``, ``Q4_0``,
  ``Q4_K``, ``Q5_K``, ``Q6_K``)

Remote operations stream only selected tensors straight into RAM via HTTP byte-range
requests without writing model shards to disk.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import numpy as np
import torch


_ST_DTYPES: dict[str, tuple[torch.dtype, int]] = {
    "BF16": (torch.bfloat16, 2),
    "F16": (torch.float16, 2),
    "F32": (torch.float32, 4),
    "F64": (torch.float64, 8),
}
if hasattr(torch, "float8_e4m3fn"):
    _ST_DTYPES["F8_E4M3"] = (torch.float8_e4m3fn, 1)
if hasattr(torch, "float8_e5m2"):
    _ST_DTYPES["F8_E5M2"] = (torch.float8_e5m2, 1)

_GGUF_TYPE_FMTS: dict[int, str] = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}

GGML_TYPE_NAMES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
}

# (block_elements, block_bytes) for GGML quantized types supported natively
_GGUF_BLOCK_SPEC: dict[int, tuple[int, int]] = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    8: (32, 34),    # Q8_0
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    30: (1, 2),     # BF16
}

SUPPORTED_GGUF_TYPES: frozenset[int] = frozenset(_GGUF_BLOCK_SPEC.keys())


def _hf_headers(extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = {"User-Agent": "weight-mri/0.7"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if extra:
        headers.update(extra)
    return headers


_ORIG_URLOPEN = urllib.request.urlopen
_COMMIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")


def _validate_commit(raw: str | None) -> str | None:
    if not raw:
        return None
    s = str(raw).strip()
    if _COMMIT_SHA_RE.match(s):
        return s.lower()
    return None


def _record_commit(current: str | None, observed: str | None, context: str = "remote fetch") -> str | None:
    """Record a validated 40-char HF commit SHA and fail loudly if a later response conflicts."""
    obs = _validate_commit(observed)
    if obs is None:
        return current
    cur = _validate_commit(current)
    if cur is None:
        return obs
    if cur != obs:
        raise RuntimeError(
            f"Conflicting HF repo commit observed during {context}: expected {cur}, got {obs}. "
            "Pin --revision to an immutable 40-character commit SHA."
        )
    return cur


class _CommitRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Capture Hugging Face's ``X-Repo-Commit`` header on 302 LFS/Xet redirects (0 extra requests)
    and strip ``Authorization`` whenever a redirect changes scheme or host:port."""

    def __init__(self) -> None:
        super().__init__()
        self.commit: str | None = None

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        c = headers.get("X-Repo-Commit") if headers is not None else None
        vc = _validate_commit(c)
        if vc:
            self.commit = _record_commit(self.commit, vc, context="HTTP redirect")
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            orig_u = urllib.parse.urlsplit(req.full_url)
            new_u = urllib.parse.urlsplit(new_req.full_url)
            if (orig_u.scheme.lower(), orig_u.netloc.lower()) != (new_u.scheme.lower(), new_u.netloc.lower()):
                for hdr_dict in (new_req.headers, new_req.unredirected_hdrs):
                    for hk in [k for k in hdr_dict if k.lower() == "authorization"]:
                        hdr_dict.pop(hk, None)
        return new_req


def _open_url_with_commit(req: urllib.request.Request, timeout: int):
    if urllib.request.urlopen is not _ORIG_URLOPEN:
        # Preserve monkeypatchability in unit tests
        return urllib.request.urlopen(req, timeout=timeout), None
    tracker = _CommitRedirectHandler()
    opener = urllib.request.build_opener(tracker)
    return opener.open(req, timeout=timeout), tracker


def _extract_commit(resp: Any, tracker: _CommitRedirectHandler | None) -> str | None:
    headers = getattr(resp, "headers", None)
    direct = _validate_commit(headers.get("X-Repo-Commit") if headers is not None else None)
    tracked = _validate_commit(tracker.commit) if (tracker is not None and tracker.commit) else None
    if direct and tracked and direct != tracked:
        raise RuntimeError(
            f"Conflicting HF repo commit between redirect and response: expected {tracked}, got {direct}"
        )
    return direct or tracked


def _urlopen_with_retry_commit(
    req: urllib.request.Request,
    timeout: int,
    retries: int = 2,
) -> tuple[bytes, str | None]:
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp, tracker = _open_url_with_commit(req, timeout=timeout)
            with resp:
                commit = _extract_commit(resp, tracker)
                return resp.read(), commit
        except (TimeoutError, urllib.error.URLError, OSError) as exc:
            # Do not retry HTTP 4xx client errors (401/403/404)
            if isinstance(exc, urllib.error.HTTPError) and 400 <= exc.code < 500:
                raise
            last_err = exc
            if attempt < retries:
                time.sleep(1.0 * (attempt + 1))
    assert last_err is not None
    raise last_err


def _http_get_with_commit(url: str, timeout: int = 60) -> tuple[bytes, str | None]:
    req = urllib.request.Request(url, headers=_hf_headers())
    return _urlopen_with_retry_commit(req, timeout=timeout)


def http_get(url: str, timeout: int = 60) -> bytes:
    data, _ = _http_get_with_commit(url, timeout=timeout)
    return data


_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)


def _http_range_with_commit(
    url: str,
    start: int,
    end: int,
    timeout: int = 120,
    retries: int = 2,
) -> tuple[bytes, str | None]:
    if start < 0 or end < start:
        raise ValueError(f"Invalid HTTP byte range: start={start}, end={end}")
    max_expected = end - start + 1
    req = urllib.request.Request(url, headers=_hf_headers({"Range": f"bytes={start}-{end}"}))
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp, tracker = _open_url_with_commit(req, timeout=timeout)
            with resp:
                status = getattr(resp, "status", None)
                if status is None and hasattr(resp, "getcode"):
                    status = resp.getcode()
                if status != 206:
                    raise RuntimeError(
                        f"Server ignored HTTP Range request (status={status}, expected 206 Partial Content) for {url}"
                    )

                commit = _extract_commit(resp, tracker)
                headers = getattr(resp, "headers", None)
                cr = headers.get("Content-Range") if headers is not None else None
                expected_len = max_expected
                if cr:
                    m = _CONTENT_RANGE_RE.match(cr.strip())
                    if not m:
                        raise RuntimeError(f"Malformed Content-Range header {cr!r} for {url}")
                    r_start, r_end = int(m.group(1)), int(m.group(2))
                    total_str = m.group(3)
                    r_total = None if total_str == "*" else int(total_str)
                    if r_total is not None and (r_total <= 0 or r_start >= r_total or r_end >= r_total):
                        raise RuntimeError(
                            f"Impossible Content-Range {cr!r} for requested bytes={start}-{end} on {url}"
                        )
                    if r_start != start or r_end < r_start or r_end > end:
                        raise RuntimeError(
                            f"Unexpected Content-Range {cr!r} for requested bytes={start}-{end} on {url}"
                        )
                    # Allow short range ONLY when legitimately clamped at exact EOF (r_end == r_total - 1)
                    if r_end < end and not (r_total is not None and r_end == r_total - 1):
                        raise RuntimeError(
                            f"Short non-EOF Content-Range {cr!r} for requested bytes={start}-{end} on {url}"
                        )
                    expected_len = r_end - r_start + 1
                elif headers is not None and headers.get("Content-Length") is not None:
                    cl = int(headers["Content-Length"])
                    if cl <= 0 or cl > max_expected:
                        raise RuntimeError(
                            f"Unexpected Content-Length={cl} (requested <= {max_expected}) on {url}"
                        )
                    expected_len = cl

                data = resp.read(expected_len + 1)
                if len(data) > expected_len:
                    raise RuntimeError(
                        f"HTTP Range response exceeded declared length ({len(data)} > {expected_len}) for {url}"
                    )
                if len(data) < expected_len:
                    raise OSError(
                        f"Truncated HTTP Range response: received {len(data)} of {expected_len} bytes for {url}"
                    )
                return data, commit
        except (TimeoutError, urllib.error.URLError, OSError) as exc:
            if isinstance(exc, urllib.error.HTTPError) and 400 <= exc.code < 500:
                raise
            last_err = exc
            if attempt < retries:
                time.sleep(1.0 * (attempt + 1))
    assert last_err is not None
    raise last_err


def http_range(url: str, start: int, end: int, timeout: int = 120, retries: int = 2) -> bytes:
    data, _ = _http_range_with_commit(url, start, end, timeout=timeout, retries=retries)
    return data


MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024

_ALL_ST_DTYPE_BYTES: dict[str, int] = {
    **{k: v[1] for k, v in _ST_DTYPES.items()},
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "U16": 2,
    "I16": 2,
    "U32": 4,
    "I32": 4,
    "U64": 8,
    "I64": 8,
}


def validate_safetensors_header_len(hdr_len: int, context: str = "safetensors") -> int:
    """Validate an unpacked uint64 safetensors JSON header length before reading."""
    if hdr_len <= 0 or hdr_len > MAX_SAFETENSORS_HEADER_BYTES:
        raise ValueError(
            f"Invalid safetensors header length ({hdr_len} bytes; max {MAX_SAFETENSORS_HEADER_BYTES}) for {context}"
        )
    return int(hdr_len)


def parse_safetensors_header_bytes(
    header_bytes: bytes,
    *,
    data_size: int | None = None,
    context: str = "safetensors",
) -> dict[str, Any]:
    if len(header_bytes) > MAX_SAFETENSORS_HEADER_BYTES:
        raise ValueError(
            f"Safetensors header exceeds {MAX_SAFETENSORS_HEADER_BYTES} bytes ({len(header_bytes)}) for {context}"
        )
    try:
        hdr = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Malformed safetensors JSON header for {context}: {exc}") from exc
    if not isinstance(hdr, dict):
        raise ValueError(f"Safetensors header must be a JSON object (got {type(hdr).__name__}) for {context}")

    non_empty_spans: list[tuple[int, int, str]] = []
    for k, info in hdr.items():
        if k == "__metadata__":
            if info is not None and not isinstance(info, dict):
                raise ValueError(f"Safetensors __metadata__ must be an object for {context}")
            continue
        if not isinstance(info, dict):
            raise ValueError(f"Safetensors entry {k!r} must be an object for {context}")
        dt = info.get("dtype")
        sh = info.get("shape")
        offs = info.get("data_offsets")
        if not isinstance(dt, str) or not dt:
            raise ValueError(f"Safetensors entry {k!r} has invalid dtype {dt!r} for {context}")
        if not isinstance(sh, list) or any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in sh):
            raise ValueError(f"Safetensors entry {k!r} has invalid shape {sh!r} for {context}")
        if (
            not isinstance(offs, list)
            or len(offs) != 2
            or any(isinstance(x, bool) or not isinstance(x, int) for x in offs)
        ):
            raise ValueError(f"Safetensors entry {k!r} has invalid data_offsets {offs!r} for {context}")
        s, e = int(offs[0]), int(offs[1])
        if s < 0 or e < s:
            raise ValueError(f"Safetensors entry {k!r} has invalid data_offsets [{s}, {e}] for {context}")
        if data_size is not None and e > data_size:
            raise ValueError(
                f"Safetensors entry {k!r} data_offsets [{s}, {e}] exceed payload size {data_size} for {context}"
            )
        bpe = _ALL_ST_DTYPE_BYTES.get(dt)
        if bpe is not None:
            numel = 1
            for d in sh:
                numel *= int(d)
            exp = numel * bpe
            if (e - s) != exp:
                raise ValueError(
                    f"Safetensors entry {k!r} byte length {e - s} != expected {exp} for {dt} {sh} in {context}"
                )
        if e > s:
            non_empty_spans.append((s, e, k))

    if len(non_empty_spans) > 1:
        non_empty_spans.sort(key=lambda x: (x[0], x[1]))
        prev_s, prev_e, prev_k = non_empty_spans[0]
        for s, e, k in non_empty_spans[1:]:
            if s < prev_e:
                raise ValueError(
                    f"Overlapping safetensors data_offsets in {context}: "
                    f"{prev_k!r} [{prev_s}, {prev_e}] overlaps {k!r} [{s}, {e}]"
                )
            if data_size is not None and s > prev_e:
                raise ValueError(
                    f"Undeclared byte gap [{prev_e}, {s}] between {prev_k!r} and {k!r} in {context}"
                )
            prev_s, prev_e, prev_k = s, e, k
    elif non_empty_spans:
        prev_s, prev_e, prev_k = non_empty_spans[0]
    else:
        prev_s, prev_e, prev_k = 0, 0, ""

    if data_size is not None:
        first_s = non_empty_spans[0][0] if non_empty_spans else 0
        if first_s != 0:
            raise ValueError(f"Undeclared leading byte gap [0, {first_s}] in {context}")
        if prev_e != data_size:
            raise ValueError(
                f"Undeclared trailing bytes in {context}: tensor payload ends at {prev_e}, file payload is {data_size} bytes"
            )
    return hdr


def decode_safetensors_tensor(
    raw: bytes,
    dtype_name: str,
    shape: list[int],
    *,
    preserve_f64: bool = False,
) -> torch.Tensor:
    numel = 1
    for d in shape:
        numel *= int(d)
    if numel == 0:
        if len(raw) != 0:
            raise ValueError(f"Expected 0 bytes for empty shape {shape}, got {len(raw)}")
        if dtype_name == "U32":
            return torch.empty(shape, dtype=torch.int64)
        if dtype_name == "I32":
            return torch.empty(shape, dtype=torch.int32)
        if preserve_f64 and dtype_name == "F64":
            return torch.empty(shape, dtype=torch.float64)
        return torch.empty(shape, dtype=torch.float32)
    if dtype_name == "U32":
        arr = np.frombuffer(raw, dtype=np.uint32).reshape(shape).copy()
        return torch.from_numpy(arr.astype(np.int64))
    if dtype_name == "I32":
        arr = np.frombuffer(raw, dtype=np.int32).reshape(shape).copy()
        return torch.from_numpy(arr)
    if dtype_name not in _ST_DTYPES:
        raise ValueError(f"Unsupported safetensors dtype: {dtype_name}")
    dt, _ = _ST_DTYPES[dtype_name]
    buf = bytearray(raw)
    t = torch.frombuffer(buf, dtype=dt).reshape(shape)
    if preserve_f64 and dt == torch.float64:
        return t.clone()
    return t.float().clone()


# ---------------------------------------------------------------------------
# MLX affine quantization unpacking (pure NumPy/PyTorch, zero mlx dependency)
# ---------------------------------------------------------------------------

def dequantize_mlx_affine(
    weight_packed: torch.Tensor | np.ndarray,
    scales: torch.Tensor | np.ndarray,
    biases: torch.Tensor | np.ndarray,
    bits: int | None = None,
    group_size: int | None = None,
) -> torch.Tensor:
    """Unpack MLX affine-quantized ``uint32`` weights (2, 4, or 8-bit) to float32.

    MLX stores each quantized matrix as three tensors:
    - ``weight``: ``uint32`` packed LSB-first along the last axis
    - ``scales``: per-group scale (shape ``[..., in_features // group_size]``)
    - ``biases``: per-group additive offset (same shape as ``scales``)
    """
    if isinstance(weight_packed, torch.Tensor):
        w_u32 = weight_packed.detach().cpu().numpy().astype(np.uint32, copy=False)
    else:
        w_u32 = np.asarray(weight_packed, dtype=np.uint32)
    if isinstance(scales, torch.Tensor):
        if not scales.is_floating_point():
            raise ValueError(f"AWQ GEMM scales must have floating-point dtype; got {scales.dtype}")
        sc = scales.detach().cpu().float().numpy()
    else:
        sc_raw = np.asarray(scales)
        if not np.issubdtype(sc_raw.dtype, np.floating):
            raise ValueError(f"AWQ GEMM scales must have floating-point dtype; got {sc_raw.dtype}")
        sc = sc_raw.astype(np.float32, copy=False)
    bi = biases.detach().cpu().float().numpy() if isinstance(biases, torch.Tensor) else np.asarray(biases, dtype=np.float32)

    n_groups = sc.shape[-1]
    packed_cols = w_u32.shape[-1]

    if bits is None:
        if group_size is not None:
            in_features = n_groups * group_size
            bits = (packed_cols * 32) // in_features
        else:
            # Infer standard MLX (bits, group_size) pair from shape ratio
            for cand_gs in (64, 128, 32):
                in_feat = n_groups * cand_gs
                if in_feat > 0 and (packed_cols * 32) % in_feat == 0:
                    cand_b = (packed_cols * 32) // in_feat
                    if cand_b in (2, 4, 8):
                        bits = cand_b
                        group_size = cand_gs
                        break
            if bits is None:
                bits = 4

    if bits not in (2, 4, 8):
        raise ValueError(f"Unsupported MLX affine bit-width: {bits} (supported: 2, 4, 8)")

    elems_per_u32 = 32 // bits
    in_features = packed_cols * elems_per_u32
    if group_size is None:
        if in_features % n_groups != 0:
            raise ValueError(f"Cannot infer MLX group_size for in_features={in_features}, n_groups={n_groups}")
        group_size = in_features // n_groups

    mask = np.uint32((1 << bits) - 1)
    shifts = np.arange(0, 32, bits, dtype=np.uint32)
    # Shape: [..., packed_cols, elems_per_u32] -> [..., in_features]
    unpacked = ((w_u32[..., None] >> shifts) & mask).astype(np.float32)
    unpacked = unpacked.reshape(*w_u32.shape[:-1], n_groups, group_size)
    out = unpacked * sc[..., None] + bi[..., None]
    out = out.reshape(*w_u32.shape[:-1], in_features)
    return torch.from_numpy(np.ascontiguousarray(out))


def is_mlx_quantized_keys(tensor_names: list[str]) -> bool:
    name_set = set(tensor_names)
    for k in tensor_names:
        if k.endswith(".weight") and (k[:-7] + ".scales") in name_set and (k[:-7] + ".biases") in name_set:
            return True
    return False


def _mlx_quant_params(config: dict[str, Any] | None) -> tuple[int | None, int | None]:
    if not config:
        return None, None
    qcfg = config.get("quantization") or config.get("quantization_config") or {}
    if isinstance(qcfg, dict):
        bits = qcfg.get("bits")
        gs = qcfg.get("group_size")
        return (
            int(bits) if isinstance(bits, int) else None,
            int(gs) if isinstance(gs, int) else None,
        )
    return None, None


def dequantize_mlx_state_dict(
    state_dict: dict[str, torch.Tensor],
    bits: int | None = None,
    group_size: int | None = None,
) -> dict[str, torch.Tensor]:
    """Unpack any MLX quantized ``(weight, scales, biases)`` triplets in a local state_dict."""
    out: dict[str, torch.Tensor] = {}
    consumed: set[str] = set()
    for k, v in state_dict.items():
        if k.endswith(".weight"):
            base = k[:-7]
            sk, bk = f"{base}.scales", f"{base}.biases"
            if sk in state_dict and bk in state_dict and not v.is_floating_point():
                out[k] = dequantize_mlx_affine(v, state_dict[sk], state_dict[bk], bits=bits, group_size=group_size)
                consumed.add(sk)
                consumed.add(bk)
                continue
        if k in consumed:
            continue
        out[k] = v
    # Drop consumed scales/biases that may have been iterated before their weight
    for k in consumed:
        out.pop(k, None)
    return out


# ---------------------------------------------------------------------------
# AutoAWQ GEMM 4-bit unpacking (pure NumPy/PyTorch, zero autoawq dependency)
# ---------------------------------------------------------------------------

_AWQ_GEMM_INV_ORDER = (0, 4, 1, 5, 2, 6, 3, 7)


def is_awq_quantized_keys(tensor_names: list[str], config: dict[str, Any] | None = None) -> bool:
    """Return True if keys contain AutoAWQ packed ``(qweight, qzeros, scales)`` triplets and config does not declare a non-AWQ method.

    Rejects both explicit non-AWQ ``quantization_config.quant_method`` (e.g. ``gptq``) and stale AWQ configs
    on purely floating-point checkpoints that contain no packed triplets.
    """
    if config and isinstance(config.get("quantization_config"), dict):
        qm_raw = config["quantization_config"].get("quant_method")
        if qm_raw is not None and str(qm_raw).strip() and str(qm_raw).strip().lower() != "awq":
            return False
    name_set = set(tensor_names)
    if any(k.endswith(".g_idx") for k in name_set):
        return False
    for k in tensor_names:
        if k.endswith(".qweight"):
            base = k[:-8]
            if f"{base}.qzeros" in name_set and f"{base}.scales" in name_set:
                return True
    return False


def awq_quant_params(config: dict[str, Any] | None) -> tuple[int, int, str]:
    """Return ``(bits, group_size, version)`` from an AWQ ``config.json`` (defaults 4, 128, 'gemm').

    Rejects explicitly configured null, non-positive, boolean, or non-integer ``bits`` / ``group_size`` values
    (and null/non-string ``version``) rather than silently falling back to defaults.
    """
    bits, gs, ver = 4, 128, "gemm"
    if config and isinstance(config.get("quantization_config"), dict):
        qcfg = config["quantization_config"]
        if "bits" in qcfg:
            raw_bits = qcfg["bits"]
            if isinstance(raw_bits, bool) or not isinstance(raw_bits, int) or raw_bits <= 0:
                raise ValueError(f"Invalid AWQ quantization_config.bits={raw_bits!r}; expected a positive integer")
            bits = int(raw_bits)
        if "group_size" in qcfg:
            raw_gs = qcfg["group_size"]
            if isinstance(raw_gs, bool) or not isinstance(raw_gs, int) or raw_gs <= 0:
                raise ValueError(f"Invalid AWQ quantization_config.group_size={raw_gs!r}; expected a positive integer")
            gs = int(raw_gs)
        if "version" in qcfg:
            raw_ver = qcfg["version"]
            if not isinstance(raw_ver, str) or not raw_ver.strip():
                raise ValueError(f"Invalid AWQ quantization_config.version={raw_ver!r}; expected a non-empty string")
            ver = raw_ver.strip().lower()
    return bits, gs, ver


def dequantize_awq_gemm(
    qweight: torch.Tensor | np.ndarray,
    qzeros: torch.Tensor | np.ndarray,
    scales: torch.Tensor | np.ndarray,
    group_size: int | None = None,
) -> torch.Tensor:
    """Unpack AutoAWQ GEMM 4-bit ``(qweight, qzeros, scales)`` to PyTorch ``[out_features, in_features]`` float32.

    AutoAWQ GEMM packs 8 4-bit output columns per int32 in bit order ``[0, 2, 4, 6, 1, 3, 5, 7]``;
    unpacking sequential columns ``0..7`` applies the inverse shift order ``[0, 4, 1, 5, 2, 6, 3, 7]``.
    """
    if isinstance(qweight, torch.Tensor):
        qw_arr = qweight.detach().cpu().numpy()
    else:
        qw_arr = np.asarray(qweight)
    if isinstance(qzeros, torch.Tensor):
        qz_arr = qzeros.detach().cpu().numpy()
    else:
        qz_arr = np.asarray(qzeros)
    if isinstance(scales, torch.Tensor):
        if not scales.is_floating_point():
            raise ValueError(f"AWQ GEMM scales must have floating-point dtype; got {scales.dtype}")
        sc = scales.detach().cpu().float().numpy()
    else:
        sc_raw = np.asarray(scales)
        if not np.issubdtype(sc_raw.dtype, np.floating):
            raise ValueError(f"AWQ GEMM scales must have floating-point dtype; got {sc_raw.dtype}")
        sc = sc_raw.astype(np.float32, copy=False)

    if qw_arr.ndim != 2 or qz_arr.ndim != 2 or sc.ndim != 2:
        raise ValueError(
            f"AWQ GEMM tensors must be 2D; got qweight={qw_arr.shape}, qzeros={qz_arr.shape}, scales={sc.shape}"
        )
    if not (np.issubdtype(qw_arr.dtype, np.integer) and np.issubdtype(qz_arr.dtype, np.integer)):
        raise ValueError(
            f"AWQ GEMM qweight/qzeros must have integer dtype; got qweight={qw_arr.dtype}, qzeros={qz_arr.dtype}"
        )

    qw_u32 = qw_arr.astype(np.int32, copy=False).view(np.uint32) if qw_arr.dtype != np.uint32 else qw_arr
    qz_u32 = qz_arr.astype(np.int32, copy=False).view(np.uint32) if qz_arr.dtype != np.uint32 else qz_arr

    in_features, packed_out = qw_u32.shape
    if in_features <= 0 or packed_out <= 0:
        raise ValueError(f"AWQ GEMM qweight dimensions must be > 0; got {qw_u32.shape}")
    out_features = packed_out * 8
    n_groups = sc.shape[0]
    if n_groups <= 0 or sc.shape[1] != out_features:
        raise ValueError(
            f"Incompatible AWQ GEMM scales shape {sc.shape} for qweight {qw_u32.shape} (expected [n_groups, {out_features}])"
        )
    if qz_u32.shape != (n_groups, packed_out):
        raise ValueError(
            f"Incompatible AWQ GEMM qzeros shape {qz_u32.shape} (expected {(n_groups, packed_out)})"
        )
    if group_size is None:
        if in_features % n_groups != 0:
            raise ValueError(f"Cannot infer AWQ group_size for in_features={in_features}, n_groups={n_groups}")
        group_size = in_features // n_groups
    elif group_size <= 0 or group_size * n_groups != in_features:
        raise ValueError(
            f"AWQ group_size={group_size} * n_groups={n_groups} != in_features={in_features}"
        )

    shifts = np.array([4 * o for o in _AWQ_GEMM_INV_ORDER], dtype=np.uint32)
    w_u4 = ((qw_u32[:, :, None] >> shifts[None, None, :]) & np.uint32(0xF)).reshape(in_features, out_features).astype(np.float32)
    z_u4 = ((qz_u32[:, :, None] >> shifts[None, None, :]) & np.uint32(0xF)).reshape(n_groups, out_features).astype(np.float32)
    sc_exp = np.repeat(sc, group_size, axis=0)
    z_exp = np.repeat(z_u4, group_size, axis=0)
    w_in_out = (w_u4 - z_exp) * sc_exp
    return torch.from_numpy(np.ascontiguousarray(w_in_out.T))


# ---------------------------------------------------------------------------
# GGUF block dequantizers (pure vectorized NumPy)
# ---------------------------------------------------------------------------

def _unpack_k4_scales_mins(scales_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpack 8 6-bit scales and 8 6-bit mins from 12-byte GGML K-quant header."""
    n = scales_raw.shape[0]
    sc = np.empty((n, 8), dtype=np.float32)
    mn = np.empty((n, 8), dtype=np.float32)
    sc[:, :4] = (scales_raw[:, :4] & 63).astype(np.float32)
    mn[:, :4] = (scales_raw[:, 4:8] & 63).astype(np.float32)
    sc[:, 4:8] = ((scales_raw[:, 8:12] & 0x0F) | ((scales_raw[:, :4] >> 6) << 4)).astype(np.float32)
    mn[:, 4:8] = ((scales_raw[:, 8:12] >> 4) | ((scales_raw[:, 4:8] >> 6) << 4)).astype(np.float32)
    return sc, mn


def decode_gguf_q8_0(raw: bytes, n_blocks: int) -> torch.Tensor:
    """Dequantize GGML Q8_0 blocks (2-byte f16 scale + 32 int8 weights per block)."""
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34)
    scales = arr[:, :2].view(np.float16).astype(np.float32)
    qs = arr[:, 2:].view(np.int8).astype(np.float32)
    return torch.from_numpy((scales * qs).reshape(-1).copy())


def decode_gguf_q4_0(raw: bytes, n_blocks: int) -> torch.Tensor:
    """Dequantize GGML Q4_0 blocks (2-byte f16 scale + 16 packed bytes = 32 weights)."""
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 18)
    d = arr[:, :2].view(np.float16).astype(np.float32)
    qs = arr[:, 2:]
    lo = (qs & 0x0F).astype(np.float32) - 8.0
    hi = (qs >> 4).astype(np.float32) - 8.0
    out = np.concatenate([lo, hi], axis=1) * d
    return torch.from_numpy(out.reshape(-1).copy())


def decode_gguf_q4_k(raw: bytes, n_blocks: int) -> torch.Tensor:
    """Dequantize GGML Q4_K super-blocks (144 bytes = 256 weights)."""
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 144)
    d = arr[:, 0:2].view(np.float16).astype(np.float32)      # (N, 1)
    dmin = arr[:, 2:4].view(np.float16).astype(np.float32)   # (N, 1)
    sc, mn = _unpack_k4_scales_mins(arr[:, 4:16])            # (N, 8)
    qs = arr[:, 16:144].reshape(n_blocks, 4, 32)

    d_sc = (d * sc).reshape(n_blocks, 4, 2, 1)
    d_mn = (dmin * mn).reshape(n_blocks, 4, 2, 1)

    lo = (qs & 0x0F).astype(np.float32)  # (N, 4, 32)
    hi = (qs >> 4).astype(np.float32)    # (N, 4, 32)
    paired = np.stack([lo, hi], axis=2)  # (N, 4, 2, 32)
    out = d_sc * paired - d_mn
    return torch.from_numpy(out.reshape(-1).copy())


def decode_gguf_q5_k(raw: bytes, n_blocks: int) -> torch.Tensor:
    """Dequantize GGML Q5_K super-blocks (176 bytes = 256 weights)."""
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 176)
    d = arr[:, 0:2].view(np.float16).astype(np.float32)
    dmin = arr[:, 2:4].view(np.float16).astype(np.float32)
    sc, mn = _unpack_k4_scales_mins(arr[:, 4:16])
    qh = arr[:, 16:48]                                       # (N, 32)
    qs = arr[:, 48:176].reshape(n_blocks, 4, 32)

    d_sc = (d * sc).reshape(n_blocks, 4, 2, 1)
    d_mn = (dmin * mn).reshape(n_blocks, 4, 2, 1)

    out_chunks = np.empty((n_blocks, 4, 2, 32), dtype=np.float32)
    for c in range(4):
        hb_lo = (((qh >> (2 * c)) & 1) << 4).astype(np.float32)
        hb_hi = (((qh >> (2 * c + 1)) & 1) << 4).astype(np.float32)
        out_chunks[:, c, 0, :] = (qs[:, c, :] & 0x0F).astype(np.float32) + hb_lo
        out_chunks[:, c, 1, :] = (qs[:, c, :] >> 4).astype(np.float32) + hb_hi
    out = d_sc * out_chunks - d_mn
    return torch.from_numpy(out.reshape(-1).copy())


def decode_gguf_q6_k(raw: bytes, n_blocks: int) -> torch.Tensor:
    """Dequantize GGML Q6_K super-blocks (210 bytes = 256 weights)."""
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 210)
    ql = arr[:, 0:128].reshape(n_blocks, 2, 64)
    qh = arr[:, 128:192].reshape(n_blocks, 2, 32)
    sc = arr[:, 192:208].view(np.int8).astype(np.float32).reshape(n_blocks, 2, 8)
    d = arr[:, 208:210].view(np.float16).astype(np.float32).reshape(n_blocks, 1, 1)

    ql_lo = ql[:, :, :32]  # (N, 2, 32)
    ql_hi = ql[:, :, 32:]  # (N, 2, 32)

    q1 = (((ql_lo & 0x0F) | (((qh >> 0) & 3) << 4)).astype(np.int16) - 32).astype(np.float32)
    q2 = (((ql_hi & 0x0F) | (((qh >> 2) & 3) << 4)).astype(np.int16) - 32).astype(np.float32)
    q3 = (((ql_lo >> 4) | (((qh >> 4) & 3) << 4)).astype(np.int16) - 32).astype(np.float32)
    q4 = (((ql_hi >> 4) | (((qh >> 6) & 3) << 4)).astype(np.int16) - 32).astype(np.float32)

    # Each group of 32 weights uses 2 consecutive scales (16 weights each)
    s0 = np.repeat(sc[:, :, 0:2], 16, axis=2)
    s2 = np.repeat(sc[:, :, 2:4], 16, axis=2)
    s4 = np.repeat(sc[:, :, 4:6], 16, axis=2)
    s6 = np.repeat(sc[:, :, 6:8], 16, axis=2)

    y = np.concatenate([q1 * s0, q2 * s2, q3 * s4, q4 * s6], axis=2) * d  # (N, 2, 128)
    return torch.from_numpy(y.reshape(-1).copy())


def _gguf_tensor_nbytes(numel: int, ttype: int, max_blocks: int | None = None) -> tuple[int, int]:
    if ttype not in _GGUF_BLOCK_SPEC:
        qname = GGML_TYPE_NAMES.get(ttype, f"type_{ttype}")
        raise ValueError(
            f"Unsupported GGUF quant type {qname} "
            f"(supported: F32, F16, BF16, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K)"
        )
    blk_el, blk_b = _GGUF_BLOCK_SPEC[ttype]
    n_blocks = numel // blk_el
    if max_blocks is not None and blk_el > 1:
        n_blocks = min(n_blocks, max_blocks)
    return n_blocks, n_blocks * blk_b


def _decode_gguf_bytes(raw: bytes, dims: list[int], ttype: int, n_blocks: int) -> torch.Tensor:
    numel = 1
    for d in dims:
        numel *= d
    if ttype == 0:
        tensor = torch.frombuffer(bytearray(raw), dtype=torch.float32).clone()
    elif ttype == 1:
        tensor = torch.frombuffer(bytearray(raw), dtype=torch.float16).float().clone()
    elif ttype == 30:
        tensor = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).float().clone()
    elif ttype == 2:
        tensor = decode_gguf_q4_0(raw, n_blocks)
    elif ttype == 8:
        tensor = decode_gguf_q8_0(raw, n_blocks)
    elif ttype == 12:
        tensor = decode_gguf_q4_k(raw, n_blocks)
    elif ttype == 13:
        tensor = decode_gguf_q5_k(raw, n_blocks)
    elif ttype == 14:
        tensor = decode_gguf_q6_k(raw, n_blocks)
    else:
        qname = GGML_TYPE_NAMES.get(ttype, f"type_{ttype}")
        raise ValueError(f"Unsupported GGUF quant type {qname}")

    # GGUF stores dims reversed relative to PyTorch [out, in] for 2D matrices
    if len(dims) == 2 and tensor.numel() == numel:
        tensor = tensor.reshape(dims[1], dims[0])
    elif len(dims) == 1 and tensor.numel() == numel:
        tensor = tensor.reshape(dims[0])
    return tensor


# ---------------------------------------------------------------------------
# GGUF header parsing & tensor reading (remote HTTP Range AND local file seek)
# ---------------------------------------------------------------------------

def parse_gguf_header_bytes(buf: bytes) -> dict[str, Any]:
    """Parse a GGUF v2/v3 binary header from an in-memory byte prefix."""
    if len(buf) < 24 or buf[:4] != b"GGUF":
        raise ValueError(f"Invalid GGUF magic: {buf[:4]!r}")
    pos = 4

    def read_fmt(fmt: str):
        nonlocal pos
        sz = struct.calcsize(fmt)
        if pos + sz > len(buf):
            raise BufferError("GGUF header truncated; increase header_mb")
        val = struct.unpack_from(fmt, buf, pos)
        pos += sz
        return val[0] if len(val) == 1 else val

    def read_str() -> str:
        nonlocal pos
        n = read_fmt("<Q")
        if pos + n > len(buf):
            raise BufferError("GGUF string truncated; increase header_mb")
        s = buf[pos : pos + n].decode("utf-8", errors="replace")
        pos += n
        return s

    def read_val(vt: int):
        nonlocal pos
        if vt == 8:
            return read_str()
        if vt == 9:
            et = read_fmt("<I")
            cnt = read_fmt("<Q")
            if et == 8:
                for _ in range(cnt):
                    n = read_fmt("<Q")
                    if pos + n > len(buf):
                        raise BufferError("GGUF string array truncated; increase header_mb")
                    pos += n
                return f"<str[{cnt}]>"
            if et in _GGUF_TYPE_FMTS:
                skip = struct.calcsize(_GGUF_TYPE_FMTS[et]) * cnt
                if pos + skip > len(buf):
                    raise BufferError("GGUF numeric array truncated; increase header_mb")
                pos += skip
                return f"<arr[{cnt}]>"
            raise ValueError(f"Unknown GGUF array element type: {et}")
        if vt not in _GGUF_TYPE_FMTS:
            raise ValueError(f"Unknown GGUF value type: {vt}")
        return read_fmt(_GGUF_TYPE_FMTS[vt])

    version = read_fmt("<I")
    n_tensors = read_fmt("<Q")
    n_kv = read_fmt("<Q")
    meta: dict[str, Any] = {}
    for _ in range(n_kv):
        k = read_str()
        vt = read_fmt("<I")
        v = read_val(vt)
        if not (isinstance(v, str) and v.startswith("<")):
            meta[k] = v

    alignment = int(meta.get("general.alignment", 32))
    tensors: dict[str, tuple[list[int], int, int]] = {}
    for _ in range(n_tensors):
        name = read_str()
        nd = read_fmt("<I")
        dims = [int(read_fmt("<Q")) for _ in range(nd)]
        ttype = int(read_fmt("<I"))
        offset = int(read_fmt("<Q"))
        tensors[name] = (dims, ttype, offset)

    data_start = ((pos + alignment - 1) // alignment) * alignment
    return {
        "version": version,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "meta": meta,
        "tensors": tensors,
        "data_start": data_start,
    }


def parse_gguf_local(path: str | Path, header_mb: int = 12) -> dict[str, Any]:
    """Parse a local ``.gguf`` file header via prefix reads (never loads full file)."""
    p = Path(path)
    with p.open("rb") as f:
        for mb in (header_mb, max(header_mb * 2, 24), 48, 128):
            f.seek(0)
            buf = f.read(mb * 1024 * 1024)
            try:
                parsed = parse_gguf_header_bytes(buf)
                parsed["local_path"] = str(p)
                parsed["filename"] = p.name
                return parsed
            except BufferError:
                if len(buf) < mb * 1024 * 1024:
                    raise
                continue
    raise RuntimeError(f"GGUF header in {p} exceeded 128 MB")


def parse_gguf_remote(
    repo_id: str,
    filename: str,
    revision: str = "main",
    header_mb: int = 12,
) -> dict[str, Any]:
    """Fetch and parse a remote GGUF header via HTTP Range (auto-retries up to 48 MB, pins commit SHA)."""
    resolved_commit: str | None = _validate_commit(revision)
    for mb in (header_mb, max(header_mb * 2, 24), 48):
        eff_rev = resolved_commit or revision
        url = f"https://huggingface.co/{repo_id}/resolve/{eff_rev}/{filename}"
        buf, commit = _http_range_with_commit(url, 0, mb * 1024 * 1024 - 1, timeout=120)
        resolved_commit = _record_commit(resolved_commit, commit, context=f"GGUF header {repo_id}/{filename}")
        try:
            parsed = parse_gguf_header_bytes(buf)
            pinned_rev = resolved_commit or revision
            parsed["repo_id"] = repo_id
            parsed["revision"] = revision
            parsed["url"] = f"https://huggingface.co/{repo_id}/resolve/{pinned_rev}/{filename}"
            parsed["filename"] = filename
            parsed["resolved_commit"] = resolved_commit
            return parsed
        except BufferError:
            continue
    raise RuntimeError(f"GGUF header in {repo_id}/{filename} exceeded 48 MB")


def read_gguf_tensor_local(
    parsed: dict[str, Any],
    name: str,
    max_blocks: int | None = None,
) -> tuple[torch.Tensor, float]:
    """Seek and decode one tensor directly from a local ``.gguf`` file."""
    if name not in parsed["tensors"]:
        raise KeyError(f"Tensor {name!r} not in GGUF {parsed.get('filename')}")
    dims, ttype, offset = parsed["tensors"][name]
    numel = 1
    for d in dims:
        numel *= d
    n_blocks, nbytes = _gguf_tensor_nbytes(numel, ttype, max_blocks=max_blocks)
    start = parsed["data_start"] + offset
    with open(parsed["local_path"], "rb") as f:
        f.seek(start)
        raw = f.read(nbytes)
    if len(raw) != nbytes:
        raise OSError(f"Truncated local GGUF tensor payload for {name}: received {len(raw)} of {nbytes} bytes")
    tensor = _decode_gguf_bytes(raw, dims, ttype, n_blocks)
    return tensor, nbytes / (1024 * 1024)


def fetch_gguf_float_slice_raw(
    parsed: dict[str, Any],
    name: str,
    max_rows: int = 256,
) -> tuple[bytes, str, list[int], float]:
    """Read up to ``max_rows`` contiguous rows of an unquantized 2D GGUF tensor (F32/F16/BF16).

    Avoids streaming full floating-point matrices when only a row prefix is needed (e.g. crystallography).
    """
    if max_rows <= 0:
        raise ValueError(f"max_rows must be > 0, got {max_rows}")
    if name not in parsed["tensors"]:
        raise KeyError(f"Tensor {name!r} not in GGUF {parsed.get('filename')}")
    dims, ttype, offset = parsed["tensors"][name]
    if ttype not in (0, 1, 30):
        raise ValueError(f"GGUF tensor {name} is quantized (ttype={ttype}), not floating-point")
    if len(dims) != 2:
        raise ValueError(f"Expected 2D GGUF tensor for slice read, got dims={dims} for {name}")
    # GGUF dims are [cols, rows] -> PyTorch shape is [rows, cols]
    n_cols, total_rows = int(dims[0]), int(dims[1])
    dt_name, elem_bytes = {0: ("F32", 4), 1: ("F16", 2), 30: ("BF16", 2)}[ttype]
    take = min(int(max_rows), total_rows)
    nbytes = take * n_cols * elem_bytes
    if nbytes == 0:
        return b"", dt_name, [take, n_cols], 0.0
    start = parsed["data_start"] + offset
    if "local_path" in parsed:
        with open(parsed["local_path"], "rb") as f:
            f.seek(start)
            raw = f.read(nbytes)
    else:
        if parsed.get("repo_id") and parsed.get("filename"):
            eff_rev = parsed.get("resolved_commit") or parsed.get("revision") or "main"
            url = f"https://huggingface.co/{parsed['repo_id']}/resolve/{eff_rev}/{parsed['filename']}"
            parsed["url"] = url
        else:
            url = parsed["url"]
        raw, commit = _http_range_with_commit(url, start, start + nbytes - 1, timeout=120)
        new_commit = _record_commit(
            parsed.get("resolved_commit"), commit, context=f"GGUF tensor slice {name}"
        )
        parsed["resolved_commit"] = new_commit
        if new_commit and parsed.get("repo_id") and parsed.get("filename"):
            parsed["url"] = f"https://huggingface.co/{parsed['repo_id']}/resolve/{new_commit}/{parsed['filename']}"
    if len(raw) != nbytes:
        raise OSError(f"Truncated GGUF tensor slice for {name}: received {len(raw)} of {nbytes} bytes")
    return raw, dt_name, [take, n_cols], len(raw) / (1024 * 1024)


def fetch_gguf_tensor_remote(
    parsed: dict[str, Any],
    name: str,
    max_q8_blocks: int | None = None,
) -> tuple[torch.Tensor, float]:
    """Stream and decode one tensor (F32/F16/BF16/Q8_0/Q4_0/Q4_K/Q5_K/Q6_K) from a GGUF binary."""
    if "local_path" in parsed:
        return read_gguf_tensor_local(parsed, name, max_blocks=max_q8_blocks)
    if name not in parsed["tensors"]:
        raise KeyError(f"Tensor {name!r} not in GGUF {parsed.get('filename')}")
    dims, ttype, offset = parsed["tensors"][name]
    numel = 1
    for d in dims:
        numel *= d
    n_blocks, nbytes = _gguf_tensor_nbytes(numel, ttype, max_blocks=max_q8_blocks)
    if nbytes == 0:
        return torch.empty(dims, dtype=torch.float32), 0.0
    if parsed.get("repo_id") and parsed.get("filename"):
        eff_rev = parsed.get("resolved_commit") or parsed.get("revision") or "main"
        url = f"https://huggingface.co/{parsed['repo_id']}/resolve/{eff_rev}/{parsed['filename']}"
        parsed["url"] = url
    else:
        url = parsed["url"]
    start = parsed["data_start"] + offset
    raw, commit = _http_range_with_commit(url, start, start + nbytes - 1, timeout=120)
    new_commit = _record_commit(
        parsed.get("resolved_commit"), commit, context=f"GGUF tensor {name}"
    )
    parsed["resolved_commit"] = new_commit
    if new_commit and parsed.get("repo_id") and parsed.get("filename"):
        parsed["url"] = f"https://huggingface.co/{parsed['repo_id']}/resolve/{new_commit}/{parsed['filename']}"
    if len(raw) != nbytes:
        raise OSError(f"Truncated GGUF tensor payload for {name}: received {len(raw)} of {nbytes} bytes")
    tensor = _decode_gguf_bytes(raw, dims, ttype, n_blocks)
    return tensor, nbytes / (1024 * 1024)


def gguf_to_hf_key(name: str) -> str:
    """Map a llama.cpp GGUF tensor name to its canonical Hugging Face name (for Theta LAPE)."""
    if name == "output_norm.weight":
        return "model.norm.weight"
    if name == "token_embd.weight":
        return "model.embed_tokens.weight"
    if name == "output.weight":
        return "lm_head.weight"
    m = re.match(r"^blk\.(\d+)\.(.+)$", name)
    if not m:
        return name
    L, suffix = m.group(1), m.group(2)
    mapping = {
        "attn_output.weight": f"model.layers.{L}.self_attn.o_proj.weight",
        "attn_v.weight": f"model.layers.{L}.self_attn.v_proj.weight",
        "attn_q.weight": f"model.layers.{L}.self_attn.q_proj.weight",
        "attn_k.weight": f"model.layers.{L}.self_attn.k_proj.weight",
        "ffn_down.weight": f"model.layers.{L}.mlp.down_proj.weight",
        "ffn_up.weight": f"model.layers.{L}.mlp.up_proj.weight",
        "ffn_gate.weight": f"model.layers.{L}.mlp.gate_proj.weight",
        "attn_norm.weight": f"model.layers.{L}.input_layernorm.weight",
        "ffn_norm.weight": f"model.layers.{L}.post_attention_layernorm.weight",
    }
    return mapping.get(suffix, name)


def select_default_gguf_scan_keys(
    parsed: dict[str, Any],
    n_o_proj: int = 2,
    n_v_proj: int = 4,
) -> list[str]:
    """Pick evenly spaced decodable ``attn_output`` and ``attn_v`` tensors in a GGUF."""
    pat = re.compile(r"^blk\.(\d+)\.(attn_output|attn_v)\.weight$")
    o_by_l: dict[int, str] = {}
    v_by_l: dict[int, str] = {}
    for name, (_, ttype, _) in parsed["tensors"].items():
        if ttype not in SUPPORTED_GGUF_TYPES:
            continue
        m = pat.match(name)
        if not m:
            continue
        L, kind = int(m.group(1)), m.group(2)
        if kind == "attn_output":
            o_by_l[L] = name
        else:
            v_by_l[L] = name

    def _pick_even(mapping: dict[int, str], count: int) -> list[str]:
        if not mapping or count <= 0:
            return []
        ls = sorted(mapping.keys())
        if len(ls) <= count:
            return [mapping[x] for x in ls]
        idxs = [int(round((i + 1) * (len(ls) - 1) / (count + 1))) for i in range(count)]
        return list(dict.fromkeys(mapping[ls[ix]] for ix in idxs))

    max_l = max(list(o_by_l.keys()) + list(v_by_l.keys()) + [0])
    if max_l >= 60:
        n_o_proj = min(n_o_proj, 1)
        n_v_proj = min(n_v_proj, 2)
    return _pick_even(o_by_l, n_o_proj) + _pick_even(v_by_l, n_v_proj)


# ---------------------------------------------------------------------------
# Hugging Face Safetensors (standard + MLX affine-quantized) HTTP Range
# ---------------------------------------------------------------------------

@dataclass
class RemoteSafetensorsIndex:
    repo_id: str
    revision: str
    prefix: str
    is_sharded: bool
    weight_map: dict[str, str]  # tensor_name -> relative filename
    single_header: dict[str, Any] | None = None
    single_data_start: int = 0
    config: dict[str, Any] = field(default_factory=dict)
    resolved_commit: str | None = None
    _shard_headers: dict[str, tuple[dict[str, Any], int]] = field(default_factory=dict, repr=False)
    _commit_lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    @property
    def tensor_names(self) -> list[str]:
        return list(self.weight_map.keys())

    @property
    def is_mlx_quantized(self) -> bool:
        return is_mlx_quantized_keys(self.tensor_names)

    @property
    def is_awq_quantized(self) -> bool:
        return is_awq_quantized_keys(self.tensor_names, self.config)

    @property
    def effective_revision(self) -> str:
        return self.resolved_commit or self.revision

    def record_commit(self, observed: str | None, context: str = "remote safetensors fetch") -> None:
        with self._commit_lock:
            self.resolved_commit = _record_commit(self.resolved_commit, observed, context=context)

    def resolve_awq_triplet(self, req_key: str) -> tuple[str, str, str] | None:
        """Return ``(qweight, qzeros, scales)`` keys if ``req_key`` maps to an AWQ packed triplet."""
        if not self.is_awq_quantized or not req_key.endswith(".weight"):
            return None
        base = req_key[:-7]
        qw = _resolve_key(self, f"{base}.qweight")
        if qw is None:
            return None
        actual_base = qw[:-8]
        qz = f"{actual_base}.qzeros"
        sc = f"{actual_base}.scales"
        if qz in self.weight_map and sc in self.weight_map:
            return qw, qz, sc
        return None

    def is_tensor_awq_quantized(self, req_key: str) -> bool:
        return self.resolve_awq_triplet(req_key) is not None

    def is_tensor_mlx_quantized(self, actual_key: str) -> bool:
        """Check whether THIS specific tensor is stored as an MLX ``U32`` affine-quantized triplet."""
        if not actual_key.endswith(".weight") or actual_key not in self.weight_map:
            return False
        base = actual_key[:-7]
        if f"{base}.scales" not in self.weight_map or f"{base}.biases" not in self.weight_map:
            return False
        base_url = f"https://huggingface.co/{self.repo_id}/resolve/{self.effective_revision}"
        hdr, _ = _get_shard_header(self, base_url, self.weight_map[actual_key])
        info = hdr.get(actual_key)
        return isinstance(info, dict) and info.get("dtype") == "U32"


def open_hf_safetensors(
    repo_id: str,
    revision: str = "main",
    prefix: str = "",
) -> RemoteSafetensorsIndex:
    """Read only the tiny JSON index/header of a Hugging Face safetensors repo (0 shards saved).

    Pins subsequent requests to the first observed 40-char ``X-Repo-Commit`` SHA and raises
    ``RuntimeError`` if a conflicting commit is observed mid-read.
    """
    cfg: dict[str, Any] = {}
    resolved_commit: str | None = _validate_commit(revision)

    def _base_url() -> str:
        return f"https://huggingface.co/{repo_id}/resolve/{resolved_commit or revision}"

    for cfg_name in (f"{prefix}config.json", "config.json"):
        try:
            cfg_raw, commit = _http_get_with_commit(f"{_base_url()}/{cfg_name}", timeout=15)
            resolved_commit = _record_commit(resolved_commit, commit, context=f"{repo_id}/{cfg_name}")
            cfg = json.loads(cfg_raw.decode("utf-8"))
            break
        except RuntimeError:
            raise
        except Exception:
            pass

    # Try sharded index first
    try:
        idx_raw, commit = _http_get_with_commit(
            f"{_base_url()}/{prefix}model.safetensors.index.json", timeout=20
        )
        resolved_commit = _record_commit(
            resolved_commit, commit, context=f"{repo_id}/{prefix}model.safetensors.index.json"
        )
        idx = json.loads(idx_raw.decode("utf-8"))
        wmap = {k: f"{prefix}{v}" for k, v in idx["weight_map"].items()}
        return RemoteSafetensorsIndex(
            repo_id=repo_id,
            revision=revision,
            prefix=prefix,
            is_sharded=True,
            weight_map=wmap,
            config=cfg,
            resolved_commit=resolved_commit,
        )
    except RuntimeError:
        raise
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
    except (KeyError, ValueError, UnicodeDecodeError):
        pass

    # Fallback: single model.safetensors file
    single_file = f"{prefix}model.safetensors"
    url = f"{_base_url()}/{single_file}"
    len_bytes, commit_len = _http_range_with_commit(url, 0, 7)
    resolved_commit = _record_commit(resolved_commit, commit_len, context=f"{repo_id}/{single_file}")
    if len(len_bytes) < 8:
        raise RuntimeError(f"Truncated safetensors header length ({len(len_bytes)} < 8 bytes) for {repo_id}/{single_file}")
    url = f"{_base_url()}/{single_file}"
    hdr_len = validate_safetensors_header_len(struct.unpack("<Q", len_bytes)[0], f"{repo_id}/{single_file}")
    hdr_raw, commit_hdr = _http_range_with_commit(url, 8, 8 + hdr_len - 1)
    resolved_commit = _record_commit(resolved_commit, commit_hdr, context=f"{repo_id}/{single_file}")
    hdr = parse_safetensors_header_bytes(hdr_raw, context=f"{repo_id}/{single_file}")
    wmap = {k: single_file for k in hdr if k != "__metadata__"}
    return RemoteSafetensorsIndex(
        repo_id=repo_id,
        revision=revision,
        prefix=prefix,
        is_sharded=False,
        weight_map=wmap,
        single_header=hdr,
        single_data_start=8 + hdr_len,
        config=cfg,
        resolved_commit=resolved_commit,
    )


_LM_WRAPPER_PREFIXES = (
    "model.language_model.",
    "language_model.model.",
    "language_model.",
    "model.",
)


def _canonical_lm_suffix(key: str) -> str:
    for prefix in _LM_WRAPPER_PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def _resolve_key_in_map(weight_map: dict[str, Any], key: str) -> str | None:
    if key in weight_map:
        return key
    suffix = _canonical_lm_suffix(key)
    for cand in (
        f"model.{suffix}",
        suffix,
        f"model.language_model.{suffix}",
        f"language_model.model.{suffix}",
        f"language_model.{suffix}",
    ):
        if cand in weight_map:
            return cand
    # Suffix fallback for custom wrappers (e.g. backbone.layers.*); skip vision/audio towers
    suffixes = [suffix]
    if ".layers." in key:
        layer_sfx = "layers." + key.split(".layers.", 1)[1]
        if layer_sfx not in suffixes:
            suffixes.append(layer_sfx)
    for cand in weight_map:
        low = cand.lower()
        if any(tok in low for tok in ("vision_tower", "vision_model", "visual.", "audio_tower", "audio_model")):
            continue
        for sfx in suffixes:
            if cand == sfx or cand.endswith("." + sfx):
                return cand
    return None


def _resolve_key(index: RemoteSafetensorsIndex, key: str) -> str | None:
    return _resolve_key_in_map(index.weight_map, key)


def _get_shard_header(idx: RemoteSafetensorsIndex, base_url: str, shard: str) -> tuple[dict[str, Any], int]:
    if not idx.is_sharded and idx.single_header is not None:
        return idx.single_header, idx.single_data_start
    if shard in idx._shard_headers:
        return idx._shard_headers[shard]
    eff_base = f"https://huggingface.co/{idx.repo_id}/resolve/{idx.effective_revision}"
    url = f"{eff_base}/{shard}"
    len_bytes, commit = _http_range_with_commit(url, 0, 7)
    idx.record_commit(commit, context=f"{idx.repo_id}/{shard} header")
    if len(len_bytes) < 8:
        raise RuntimeError(f"Truncated safetensors header length ({len(len_bytes)} < 8 bytes) for {idx.repo_id}/{shard}")
    eff_base = f"https://huggingface.co/{idx.repo_id}/resolve/{idx.effective_revision}"
    url = f"{eff_base}/{shard}"
    hdr_len = validate_safetensors_header_len(struct.unpack("<Q", len_bytes)[0], f"{idx.repo_id}/{shard}")
    hdr_raw, commit2 = _http_range_with_commit(url, 8, 8 + hdr_len - 1)
    idx.record_commit(commit2, context=f"{idx.repo_id}/{shard} header")
    hdr = parse_safetensors_header_bytes(hdr_raw, context=f"{idx.repo_id}/{shard}")
    data_start = 8 + hdr_len
    idx._shard_headers[shard] = (hdr, data_start)
    return hdr, data_start


def get_hf_tensor_meta(idx: RemoteSafetensorsIndex, key: str) -> tuple[str, list[int]] | None:
    """Return ``(native_dtype, shape)`` from cached/fetched safetensors header without streaming tensor data."""
    actual = _resolve_key(idx, key)
    if actual is None:
        return None
    base_url = f"https://huggingface.co/{idx.repo_id}/resolve/{idx.effective_revision}"
    shard = idx.weight_map[actual]
    hdr, _ = _get_shard_header(idx, base_url, shard)
    info = hdr.get(actual)
    if not isinstance(info, dict) or "dtype" not in info or "shape" not in info:
        return None
    return str(info["dtype"]), [int(d) for d in info["shape"]]


def get_hf_tensor_shape(idx: RemoteSafetensorsIndex, key: str) -> list[int] | None:
    """Return tensor shape from cached/fetched safetensors header without streaming tensor data."""
    base_url = f"https://huggingface.co/{idx.repo_id}/resolve/{idx.effective_revision}"
    if idx.is_awq_quantized and key.endswith(".weight"):
        triplet = idx.resolve_awq_triplet(key)
        if triplet is not None:
            qw_k, _, sc_k = triplet
            hdr_qw, _ = _get_shard_header(idx, base_url, idx.weight_map[qw_k])
            hdr_sc, _ = _get_shard_header(idx, base_url, idx.weight_map[sc_k])
            info_qw = hdr_qw.get(qw_k)
            info_sc = hdr_sc.get(sc_k)
            if not (isinstance(info_qw, dict) and isinstance(info_sc, dict)):
                return None
            qw_shape = [int(d) for d in info_qw.get("shape", [])]
            sc_shape = [int(d) for d in info_sc.get("shape", [])]
            if len(qw_shape) == 2 and len(sc_shape) == 2:
                return [sc_shape[1], qw_shape[0]]
            return None
    actual = _resolve_key(idx, key)
    if actual is None:
        return None
    shard = idx.weight_map[actual]
    hdr, _ = _get_shard_header(idx, base_url, shard)
    info = hdr.get(actual)
    if not isinstance(info, dict) or "shape" not in info:
        return None
    return [int(d) for d in info["shape"]]


def _fetch_raw_safetensors_key(
    idx: RemoteSafetensorsIndex,
    base_url: str,
    actual_key: str,
) -> tuple[torch.Tensor, str, int]:
    shard = idx.weight_map[actual_key]
    hdr, data_start = _get_shard_header(idx, base_url, shard)
    eff_base = f"https://huggingface.co/{idx.repo_id}/resolve/{idx.effective_revision}"
    info = hdr[actual_key]
    s, e = info["data_offsets"]
    if s < 0 or e < s:
        raise RuntimeError(f"Invalid safetensors data_offsets [{s}, {e}] for {idx.repo_id}/{actual_key}")
    if e == s:
        return decode_safetensors_tensor(b"", info["dtype"], info["shape"]), info["dtype"], 0
    raw, commit = _http_range_with_commit(f"{eff_base}/{shard}", data_start + s, data_start + e - 1)
    idx.record_commit(commit, context=f"{idx.repo_id}/{actual_key}")
    if len(raw) != (e - s):
        raise OSError(f"Truncated safetensors tensor payload for {idx.repo_id}/{actual_key}: received {len(raw)} of {e - s} bytes")
    return decode_safetensors_tensor(raw, info["dtype"], info["shape"]), info["dtype"], len(raw)


def stream_hf_tensors(
    repo_id: str,
    keys: list[str],
    revision: str = "main",
    prefix: str = "",
    index: RemoteSafetensorsIndex | None = None,
    *,
    preserve_f64: bool = False,
) -> tuple[dict[str, torch.Tensor], float, float]:
    """Stream exact named tensors from a HF safetensors repo directly into RAM.

    Automatically unpacks MLX affine-quantized ``U32`` tensors (fetching matching
    ``.scales`` and ``.biases`` via HTTP Range) into float32.
    Returns ``(tensors_by_requested_key, total_mb_streamed, elapsed_seconds)``.
    """
    t0 = time.time()
    idx = index or open_hf_safetensors(repo_id, revision=revision, prefix=prefix)
    base_url = f"https://huggingface.co/{repo_id}/resolve/{idx.effective_revision}"
    mlx_bits, mlx_gs = _mlx_quant_params(idx.config)

    by_shard: dict[str, list[tuple[str, str]]] = {}
    awq_triplets: list[tuple[str, str, str, str]] = []
    for req_key in keys:
        # Prioritize packed AWQ triplet over any coexisting shadowing '.weight' tensor!
        if idx.is_awq_quantized and req_key.endswith(".weight"):
            triplet = idx.resolve_awq_triplet(req_key)
            if triplet is not None:
                awq_triplets.append((req_key, triplet[0], triplet[1], triplet[2]))
                continue
        actual = _resolve_key(idx, req_key)
        if actual is not None:
            shard = idx.weight_map[actual]
            by_shard.setdefault(shard, []).append((req_key, actual))
            continue

    out: dict[str, torch.Tensor] = {}
    total_bytes = 0
    for shard, pairs in by_shard.items():
        hdr, data_start = _get_shard_header(idx, base_url, shard)
        for req_key, actual in pairs:
            info = hdr[actual]
            s, e = info["data_offsets"]
            if s < 0 or e < s:
                raise RuntimeError(f"Invalid safetensors data_offsets [{s}, {e}] for {repo_id}/{actual}")
            if e == s:
                raw = b""
            else:
                url = f"https://huggingface.co/{repo_id}/resolve/{idx.effective_revision}/{shard}"
                raw, commit = _http_range_with_commit(url, data_start + s, data_start + e - 1)
                idx.record_commit(commit, context=f"{repo_id}/{actual}")
                if len(raw) != (e - s):
                    raise OSError(f"Truncated safetensors tensor payload for {repo_id}/{actual}: received {len(raw)} of {e - s} bytes")
                total_bytes += len(raw)
            ten = decode_safetensors_tensor(raw, info["dtype"], info["shape"], preserve_f64=preserve_f64)

            # Transparent MLX 2/4/8-bit unpacking
            if info["dtype"] == "U32" and actual.endswith(".weight"):
                base = actual[:-7]
                sk, bk = f"{base}.scales", f"{base}.biases"
                if sk in idx.weight_map and bk in idx.weight_map:
                    sc, _, nb_s = _fetch_raw_safetensors_key(idx, base_url, sk)
                    bi, _, nb_b = _fetch_raw_safetensors_key(idx, base_url, bk)
                    total_bytes += nb_s + nb_b
                    ten = dequantize_mlx_affine(ten, sc, bi, bits=mlx_bits, group_size=mlx_gs)

            out[req_key] = ten

    if awq_triplets:
        awq_bits, awq_gs, awq_ver = awq_quant_params(idx.config)
        if awq_bits != 4 or awq_ver != "gemm":
            raise ValueError(
                f"Unsupported AWQ quantization format (bits={awq_bits}, version={awq_ver!r}); only 4-bit GEMM is supported"
            )
        for req_key, qw_k, qz_k, sc_k in awq_triplets:
            qw, _, nb_w = _fetch_raw_safetensors_key(idx, base_url, qw_k)
            qz, _, nb_z = _fetch_raw_safetensors_key(idx, base_url, qz_k)
            sc, _, nb_s = _fetch_raw_safetensors_key(idx, base_url, sc_k)
            total_bytes += nb_w + nb_z + nb_s
            out[req_key] = dequantize_awq_gemm(qw, qz, sc, group_size=awq_gs)

    return out, total_bytes / (1024 * 1024), time.time() - t0


def stream_hf_tensor_slice_raw(
    repo_id: str,
    key: str,
    max_rows: int = 256,
    *,
    revision: str = "main",
    prefix: str = "",
    index: RemoteSafetensorsIndex | None = None,
    row_offset: int = 0,
    timeout: int = 120,
) -> tuple[bytes, str, list[int], float]:
    """Stream raw bytes of up to ``max_rows`` contiguous rows of a 2D HF safetensors tensor.

    Preserves native bit representation (e.g., exact BF16/F16/F8_E4M3 bytes) without re-casting.
    Returns ``(raw_bytes, native_dtype_name, slice_shape, mb_streamed)``.
    """
    if row_offset < 0:
        raise ValueError(f"row_offset must be >= 0, got {row_offset}")
    idx = index or open_hf_safetensors(repo_id, revision=revision, prefix=prefix)
    actual = _resolve_key(idx, key)
    if actual is None:
        raise KeyError(f"Tensor {key!r} not found in {repo_id}")
    base_url = f"https://huggingface.co/{repo_id}/resolve/{idx.effective_revision}"
    shard = idx.weight_map[actual]
    hdr, data_start = _get_shard_header(idx, base_url, shard)
    info = hdr[actual]
    dtype_name = str(info["dtype"])
    shape = [int(d) for d in info["shape"]]
    if len(shape) == 2:
        total_rows, n_cols = shape
    elif len(shape) == 3:
        # Packed 3D MoE tensor [num_experts, rows, cols] -> contiguous [num_experts * rows, cols]
        total_rows, n_cols = shape[0] * shape[1], shape[2]
    else:
        raise ValueError(f"Expected 2D or 3D tensor for slice read, got {shape} for {actual}")
    bpe_map = {
        "U32": 4, "I32": 4, "U8": 1, "I8": 1, "U16": 2, "I16": 2, "I64": 8, "U64": 8,
        "F8_E4M3": 1, "F8_E5M2": 1,
    }
    elem_bytes = _ST_DTYPES[dtype_name][1] if dtype_name in _ST_DTYPES else bpe_map.get(dtype_name)
    if elem_bytes is None:
        raise ValueError(f"Unsupported safetensors dtype for raw slice: {dtype_name}")
    if row_offset >= total_rows or max_rows <= 0:
        return b"", dtype_name, [0, n_cols], 0.0
    take = min(int(max_rows), total_rows - int(row_offset))
    s_off, e_off = info["data_offsets"]
    if s_off < 0 or e_off < s_off:
        raise RuntimeError(f"Invalid safetensors data_offsets [{s_off}, {e_off}] for {repo_id}/{actual}")
    nbytes = take * n_cols * elem_bytes
    if nbytes == 0:
        return b"", dtype_name, [take, n_cols], 0.0
    start = data_start + s_off + int(row_offset) * n_cols * elem_bytes
    if start + nbytes > data_start + e_off:
        raise RuntimeError(f"Slice range exceeds tensor data_offsets for {repo_id}/{actual}")
    url = f"https://huggingface.co/{repo_id}/resolve/{idx.effective_revision}/{shard}"
    raw, commit = _http_range_with_commit(url, start, start + nbytes - 1, timeout=timeout)
    idx.record_commit(commit, context=f"{repo_id}/{actual}[{row_offset}:{row_offset + take}]")
    if len(raw) != nbytes:
        raise OSError(
            f"Truncated safetensors slice payload for {repo_id}/{actual}: received {len(raw)} of {nbytes} bytes"
        )
    return raw, dtype_name, [take, n_cols], len(raw) / (1024 * 1024)


def _fetch_safetensors_row(
    idx: RemoteSafetensorsIndex,
    base_url: str,
    actual_key: str,
    row_idx: int,
) -> tuple[torch.Tensor, str]:
    shard = idx.weight_map[actual_key]
    hdr, data_start = _get_shard_header(idx, base_url, shard)
    eff_base = f"https://huggingface.co/{idx.repo_id}/resolve/{idx.effective_revision}"
    info = hdr[actual_key]
    dtype_name = info["dtype"]
    elem_bytes = 4 if dtype_name == "U32" else _ST_DTYPES[dtype_name][1]
    n_rows, n_cols = info["shape"]
    if not (0 <= row_idx < n_rows):
        raise IndexError(f"row_idx={row_idx} out of range for vocab_size={n_rows}")
    if int(n_cols) == 0:
        return decode_safetensors_tensor(b"", dtype_name, [0]), dtype_name
    s_off, e_off = info["data_offsets"]
    if s_off < 0 or e_off < s_off:
        raise RuntimeError(f"Invalid safetensors data_offsets [{s_off}, {e_off}] for {idx.repo_id}/{actual_key}")
    nbytes = int(n_cols) * elem_bytes
    row_start = data_start + s_off + row_idx * nbytes
    if row_start + nbytes > data_start + e_off:
        raise RuntimeError(f"Row range exceeds declared data_offsets for {idx.repo_id}/{actual_key}[{row_idx}]")
    raw, commit = _http_range_with_commit(f"{eff_base}/{shard}", row_start, row_start + nbytes - 1)
    idx.record_commit(commit, context=f"{idx.repo_id}/{actual_key}[{row_idx}]")
    if len(raw) != nbytes:
        raise OSError(f"Truncated safetensors row payload for {idx.repo_id}/{actual_key}[{row_idx}]: {len(raw)} < {nbytes}")
    return decode_safetensors_tensor(raw, dtype_name, [n_cols]), dtype_name


def stream_hf_embed_row(
    repo_id: str,
    row_idx: int,
    key: str = "model.embed_tokens.weight",
    revision: str = "main",
    prefix: str = "",
    index: RemoteSafetensorsIndex | None = None,
) -> torch.Tensor:
    """Stream a single embedding row (~1.5–8 KB) from a HF safetensors or MLX repo."""
    idx = index or open_hf_safetensors(repo_id, revision=revision, prefix=prefix)
    base_url = f"https://huggingface.co/{repo_id}/resolve/{idx.effective_revision}"
    actual = _resolve_key(idx, key)
    if actual is None:
        raise KeyError(f"Embedding tensor {key!r} not found in {repo_id}")

    row, dtype_name = _fetch_safetensors_row(idx, base_url, actual, row_idx)
    if row.numel() > 0 and dtype_name == "U32" and actual.endswith(".weight"):
        base = actual[:-7]
        sk, bk = f"{base}.scales", f"{base}.biases"
        if sk in idx.weight_map and bk in idx.weight_map:
            mlx_bits, mlx_gs = _mlx_quant_params(idx.config)
            sc, _ = _fetch_safetensors_row(idx, base_url, sk, row_idx)
            bi, _ = _fetch_safetensors_row(idx, base_url, bk, row_idx)
            row = dequantize_mlx_affine(row, sc, bi, bits=mlx_bits, group_size=mlx_gs)
    return row


def _fetch_safetensors_rows(
    idx: RemoteSafetensorsIndex,
    base_url: str,
    actual_key: str,
    n_rows: int,
    timeout: int = 120,
    *,
    row_offset: int = 0,
    preserve_f64: bool = False,
) -> tuple[torch.Tensor, str, int]:
    if row_offset < 0:
        raise ValueError(f"row_offset must be >= 0, got {row_offset}")
    shard = idx.weight_map[actual_key]
    hdr, data_start = _get_shard_header(idx, base_url, shard)
    eff_base = f"https://huggingface.co/{idx.repo_id}/resolve/{idx.effective_revision}"
    info = hdr[actual_key]
    dtype_name = info["dtype"]
    elem_bytes = 4 if dtype_name == "U32" else _ST_DTYPES[dtype_name][1]
    total_rows, n_cols = info["shape"]
    if row_offset >= int(total_rows) or n_rows <= 0:
        empty_dt = torch.float64 if (preserve_f64 and dtype_name == "F64") else torch.float32
        return torch.empty((0, int(n_cols)), dtype=empty_dt), dtype_name, 0
    take = min(int(n_rows), int(total_rows) - int(row_offset))
    s_off, e_off = info["data_offsets"]
    if s_off < 0 or e_off < s_off:
        raise RuntimeError(f"Invalid safetensors data_offsets [{s_off}, {e_off}] for {idx.repo_id}/{actual_key}")
    start = data_start + s_off + int(row_offset) * int(n_cols) * elem_bytes
    nbytes = take * int(n_cols) * elem_bytes
    if nbytes == 0:
        empty_dt = torch.float64 if (preserve_f64 and dtype_name == "F64") else torch.float32
        return torch.empty((take, int(n_cols)), dtype=empty_dt), dtype_name, 0
    if start + nbytes > data_start + e_off:
        raise RuntimeError(
            f"Row slice range exceeds declared data_offsets for {idx.repo_id}/{actual_key}[{row_offset}:{row_offset + take}]"
        )
    raw, commit = _http_range_with_commit(f"{eff_base}/{shard}", start, start + nbytes - 1, timeout=timeout)
    idx.record_commit(commit, context=f"{idx.repo_id}/{actual_key}[{row_offset}:{row_offset + take}]")
    if len(raw) != nbytes:
        raise OSError(
            f"Truncated safetensors row slice for {idx.repo_id}/{actual_key}: received {len(raw)} of {nbytes} bytes"
        )
    return decode_safetensors_tensor(raw, dtype_name, [take, int(n_cols)], preserve_f64=preserve_f64), dtype_name, len(raw)


def stream_hf_embed_rows(
    repo_id: str,
    n_rows: int,
    key: str = "lm_head.weight",
    revision: str = "main",
    prefix: str = "",
    index: RemoteSafetensorsIndex | None = None,
    timeout: int = 120,
    *,
    row_offset: int = 0,
    preserve_f64: bool = False,
) -> tuple[torch.Tensor, float]:
    """Stream up to ``n_rows`` contiguous rows starting at ``row_offset`` of a 2D HF safetensors/MLX tensor.

    Returns ``(tensor_float32_or_f64, mb_streamed)``.
    """
    idx = index or open_hf_safetensors(repo_id, revision=revision, prefix=prefix)
    base_url = f"https://huggingface.co/{repo_id}/resolve/{idx.effective_revision}"
    actual = _resolve_key(idx, key)
    if actual is None:
        raise KeyError(f"Embedding tensor {key!r} not found in {repo_id}")

    rows, dtype_name, total_bytes = _fetch_safetensors_rows(
        idx, base_url, actual, n_rows, timeout=timeout, row_offset=row_offset, preserve_f64=preserve_f64
    )
    if rows.shape[0] > 0 and dtype_name == "U32" and actual.endswith(".weight"):
        base = actual[:-7]
        sk, bk = f"{base}.scales", f"{base}.biases"
        if sk in idx.weight_map and bk in idx.weight_map:
            mlx_bits, mlx_gs = _mlx_quant_params(idx.config)
            sc, _, nb_s = _fetch_safetensors_rows(
                idx, base_url, sk, int(rows.shape[0]), timeout=timeout, row_offset=row_offset
            )
            bi, _, nb_b = _fetch_safetensors_rows(
                idx, base_url, bk, int(rows.shape[0]), timeout=timeout, row_offset=row_offset
            )
            total_bytes += nb_s + nb_b
            rows = dequantize_mlx_affine(rows, sc, bi, bits=mlx_bits, group_size=mlx_gs)
    out = rows if (preserve_f64 and rows.dtype == torch.float64) else rows.float()
    return out, total_bytes / (1024 * 1024)


def select_default_scan_keys(
    tensor_names: list[str],
    n_o_proj: int = 2,
    n_v_proj: int = 4,
) -> list[str]:
    """Automatically choose evenly spaced attention ``o_proj`` and ``v_proj`` keys."""
    layer_re = re.compile(r"(?:^|\.)layers\.(\d+)\.")
    o_by_layer: dict[int, str] = {}
    v_by_layer: dict[int, str] = {}
    for name in tensor_names:
        low = name.lower()
        if any(tok in low for tok in ("vision_tower", "vision_model", "visual.", "audio_tower", "audio_model")):
            continue
        m = layer_re.search(name)
        if not m:
            continue
        L = int(m.group(1))
        if name.endswith((".self_attn.o_proj.weight", ".attention.wo.weight", ".self_attn.out_proj.weight")):
            o_by_layer[L] = name
        elif name.endswith((".self_attn.v_proj.weight", ".attention.wv.weight")):
            v_by_layer[L] = name

    def _pick_even(mapping: dict[int, str], count: int) -> list[str]:
        if not mapping or count <= 0:
            return []
        ls = sorted(mapping.keys())
        if len(ls) <= count:
            return [mapping[x] for x in ls]
        idxs = [int(round((i + 1) * (len(ls) - 1) / (count + 1))) for i in range(count)]
        seen: set[int] = set()
        picked: list[str] = []
        for ix in idxs:
            if ix not in seen:
                seen.add(ix)
                picked.append(mapping[ls[ix]])
        return picked

    max_layer = max(list(o_by_layer.keys()) + list(v_by_layer.keys()) + [0])
    if max_layer >= 60:
        n_o_proj = min(n_o_proj, 1)
        n_v_proj = min(n_v_proj, 2)

    picked = _pick_even(o_by_layer, n_o_proj) + _pick_even(v_by_layer, n_v_proj)
    if picked:
        return picked

    generic = [
        n
        for n in tensor_names
        if n.endswith(".weight")
        and not any(skip in n.lower() for skip in ("embed", "norm", "lm_head", "wte", "wpe"))
    ]
    if not generic:
        return []
    count = min(max(n_o_proj + n_v_proj, 1), len(generic))
    if len(generic) <= count:
        return generic
    idxs = [int(round((i + 1) * (len(generic) - 1) / (count + 1))) for i in range(count)]
    return list(dict.fromkeys(generic[ix] for ix in idxs))


def infer_num_layers(
    tensor_names: list[str],
    config: dict[str, Any] | None = None,
    gguf_meta: dict[str, Any] | None = None,
) -> int:
    """Infer transformer layer count from config, GGUF metadata, or tensor names."""
    if config:
        for container in (config, config.get("text_config") or {}):
            if isinstance(container, dict):
                for key in ("num_hidden_layers", "n_layer", "num_layers"):
                    val = container.get(key)
                    if isinstance(val, int) and val > 0:
                        return val
    if gguf_meta:
        for k, v in gguf_meta.items():
            if k.endswith(".block_count") and isinstance(v, int) and v > 0:
                return v
    pat = re.compile(r"(?:^|\.)(?:layers|blk|h)\.(\d+)\.")
    indices = [int(m.group(1)) for name in tensor_names if (m := pat.search(name))]
    return (max(indices) + 1) if indices else 0


def pick_default_gguf_file(repo_id: str, revision: str = "main") -> str:
    """Choose the best GGUF file in a Hugging Face repo for binary inspection."""
    from huggingface_hub import HfApi

    api = HfApi()
    files = [
        f.path
        for f in api.list_repo_tree(repo_id, revision=revision, recursive=True)
        if f.path.endswith(".gguf") and "mmproj" not in f.path.lower() and "-00002-of-" not in f.path
    ]
    if not files:
        raise FileNotFoundError(f"No .gguf files found in {repo_id}")
    for pat in ("BF16", "bf16", "F16", "f16", "Q8_0", "q8_0", "Q6_K", "q6_k", "Q4_K_M", "q4_k_m"):
        for f in files:
            if pat in f:
                return f
    return sorted(files)[0]


def block_uniqueness_stats(
    tensor: torch.Tensor,
    block_size: int = 64,
    max_blocks: int = 1000,
) -> dict[str, float]:
    """Measure unique float values per block (catches baked 4-bit QLoRA dequantization grids)."""
    flat = tensor.detach().cpu().float().numpy().ravel()
    n_blocks = min(flat.size // block_size, max_blocks)
    if n_blocks <= 0:
        return {"mean_unique": float(np.unique(flat).size), "min_unique": float(np.unique(flat).size)}
    blks = flat[: n_blocks * block_size].reshape(n_blocks, block_size)
    s = np.sort(blks, axis=1)
    # Count unique elements per row cleanly in vectorized NumPy
    uniq_counts = 1 + (s[:, 1:] != s[:, :-1]).sum(axis=1)
    return {
        "mean_unique": round(float(uniq_counts.mean()), 2),
        "min_unique": float(int(uniq_counts.min())),
    }


def _chunked_norm_f64(x: torch.Tensor, chunk: int = 4_194_304) -> float:
    flat = x.reshape(-1)
    acc = 0.0
    for s in range(0, flat.numel(), chunk):
        c = flat[s : s + chunk].double()
        acc += float(torch.dot(c, c).item())
    return float(np.sqrt(max(acc, 0.0)))


def _chunked_dot_f64(a: torch.Tensor, b: torch.Tensor, chunk: int = 4_194_304) -> float:
    fa, fb = a.reshape(-1), b.reshape(-1)
    acc = 0.0
    for s in range(0, fa.numel(), chunk):
        acc += float(torch.dot(fa[s : s + chunk].double(), fb[s : s + chunk].double()).item())
    return acc


def compare_tensors_forensics(
    target: torch.Tensor,
    ref: torch.Tensor,
    compute_svd: bool = True,
) -> dict[str, Any]:
    """Compute bit-equality, relative diff, norm ratio, cosine, SVD scar, and block uniqueness."""
    t_f = target.float()
    r_f = ref.float()
    if t_f.shape != r_f.shape:
        return {"shape_mismatch": [list(t_f.shape), list(r_f.shape)]}
    if t_f.numel() == 0:
        return {"invalid_tensor": "empty_tensor", "shape": list(t_f.shape)}
    t_finite = bool(torch.isfinite(t_f).all().item())
    r_finite = bool(torch.isfinite(r_f).all().item())
    if not t_finite or not r_finite:
        which = "target_and_ref" if (not t_finite and not r_finite) else ("target" if not t_finite else "ref")
        return {"invalid_tensor": f"non_finite_{which}", "shape": list(t_f.shape)}
    diff = t_f - r_f
    max_abs = float(diff.abs().max().item())
    r_norm = _chunked_norm_f64(r_f)
    t_norm = _chunked_norm_f64(t_f)
    d_norm = _chunked_norm_f64(diff)
    rel_diff = d_norm / (r_norm + 1e-12)
    norm_ratio = t_norm / (r_norm + 1e-12)
    cos = float(_chunked_dot_f64(t_f, r_f) / (t_norm * r_norm + 1e-12))
    res: dict[str, Any] = {
        "shape": list(t_f.shape),
        "exact_equal": max_abs == 0.0,
        "max_abs_diff": max_abs,
        "rel_diff": rel_diff,
        "norm_ratio": norm_ratio,
        "cosine": cos,
    }
    if compute_svd and t_f.ndim == 2 and rel_diff > 1e-6 and min(t_f.shape) >= 8:
        q = min(8, min(t_f.shape))
        _, S, _ = torch.svd_lowrank(diff, q=q, niter=4)
        top1_e = float((S[0].item() ** 2) / (d_norm * d_norm + 1e-12))
        res["top1_svd_energy"] = top1_e
        res["top3_svals"] = [round(float(x), 3) for x in S[:3].tolist()]
    if t_f.ndim == 2 and t_f.numel() >= 4096:
        tu = block_uniqueness_stats(t_f)
        ru = block_uniqueness_stats(r_f)
        res["target_block_uniq_mean"] = tu["mean_unique"]
        res["ref_block_uniq_mean"] = ru["mean_unique"]
        # Baked 4-bit NF4 QLoRA into BF16 signature: ~6–14% diffuse error, low rank-1 energy,
        # and depressed 64-element block uniqueness relative to BF16 parent.
        res["baked_4bit_suspect"] = bool(
            0.06 <= rel_diff <= 0.14
            and res.get("top1_svd_energy", 1.0) < 0.08
            and (ru["mean_unique"] - tu["mean_unique"]) >= 3.5
        )
    return res


@dataclass
class LocalSafetensorsStore:
    """Unified read/patch interface for single ``.safetensors`` files and sharded HF directories."""

    root: Path
    is_dir: bool
    is_sharded: bool
    weight_map: dict[str, Path]  # tensor_name -> absolute shard Path
    config: dict[str, Any] = field(default_factory=dict)
    resolved_commit: str | None = None
    _headers: dict[Path, dict[str, Any]] = field(default_factory=dict, repr=False)

    def _get_header(self, shard_path: Path) -> dict[str, Any]:
        cached = self._headers.get(shard_path)
        if cached is not None:
            return cached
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
        self._headers[shard_path] = hdr
        return hdr

    def get_tensor_meta(self, key: str) -> tuple[str, list[int]] | None:
        """Return ``(native_dtype, shape)`` from local safetensors header without loading data."""
        if key not in self.weight_map:
            return None
        info = self._get_header(self.weight_map[key]).get(key)
        if not isinstance(info, dict) or "dtype" not in info or "shape" not in info:
            return None
        return str(info["dtype"]), [int(d) for d in info["shape"]]

    @property
    def tensor_names(self) -> list[str]:
        return list(self.weight_map.keys())

    @property
    def is_mlx_quantized(self) -> bool:
        return is_mlx_quantized_keys(self.tensor_names)

    @property
    def is_awq_quantized(self) -> bool:
        return is_awq_quantized_keys(self.tensor_names, self.config)

    def resolve_awq_triplet(self, key: str) -> tuple[str, str, str] | None:
        if not self.is_awq_quantized or not key.endswith(".weight"):
            return None
        base = key[:-7]
        qw = _resolve_key_in_map(self.weight_map, f"{base}.qweight")
        if qw is None:
            return None
        actual_base = qw[:-8]
        qz, sc = f"{actual_base}.qzeros", f"{actual_base}.scales"
        if qz in self.weight_map and sc in self.weight_map:
            return qw, qz, sc
        return None

    def is_tensor_awq_quantized(self, key: str) -> bool:
        return self.resolve_awq_triplet(key) is not None

    def get_tensor_shape(self, key: str) -> list[int] | None:
        """Return tensor shape directly from local safetensors header without loading data."""
        from safetensors import safe_open

        if self.is_awq_quantized and key.endswith(".weight"):
            triplet = self.resolve_awq_triplet(key)
            if triplet is not None:
                qw_k, _, sc_k = triplet
                with safe_open(str(self.weight_map[qw_k]), framework="pt", device="cpu") as f:
                    qw_shape = [int(d) for d in f.get_slice(qw_k).get_shape()]
                with safe_open(str(self.weight_map[sc_k]), framework="pt", device="cpu") as f:
                    sc_shape = [int(d) for d in f.get_slice(sc_k).get_shape()]
                if len(qw_shape) == 2 and len(sc_shape) == 2:
                    return [sc_shape[1], qw_shape[0]]
                return None
        if key not in self.weight_map:
            return None
        with safe_open(str(self.weight_map[key]), framework="pt", device="cpu") as f:
            return [int(d) for d in f.get_slice(key).get_shape()]

    def read_tensor_slice_raw(
        self,
        key: str,
        max_rows: int = 256,
        row_offset: int = 0,
    ) -> tuple[bytes, str, list[int]]:
        """Read raw contiguous row bytes + native safetensors dtype directly from a local shard."""
        if row_offset < 0:
            raise ValueError(f"row_offset must be >= 0, got {row_offset}")
        if key not in self.weight_map:
            raise KeyError(f"Tensor {key!r} not found in local store {self.root}")
        shard_path = self.weight_map[key]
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
            data_start = 8 + hdr_len
            info = hdr[key]
            dtype_name = str(info["dtype"])
            shape = [int(d) for d in info["shape"]]
            if len(shape) == 2:
                total_rows, n_cols = shape
            elif len(shape) == 3:
                total_rows, n_cols = shape[0] * shape[1], shape[2]
            else:
                raise ValueError(f"Expected 2D or 3D tensor for slice read, got {shape} for {key}")
            bpe_map = {
        "U32": 4, "I32": 4, "U8": 1, "I8": 1, "U16": 2, "I16": 2, "I64": 8, "U64": 8,
        "F8_E4M3": 1, "F8_E5M2": 1,
    }
            elem_bytes = _ST_DTYPES[dtype_name][1] if dtype_name in _ST_DTYPES else bpe_map.get(dtype_name)
            if elem_bytes is None:
                raise ValueError(f"Unsupported safetensors dtype for raw slice: {dtype_name}")
            if row_offset >= total_rows or max_rows <= 0:
                return b"", dtype_name, [0, n_cols]
            take = min(int(max_rows), total_rows - int(row_offset))
            s_off, e_off = info["data_offsets"]
            if s_off < 0 or e_off < s_off:
                raise RuntimeError(f"Invalid safetensors data_offsets [{s_off}, {e_off}] in {shard_path}")
            nbytes = take * n_cols * elem_bytes
            if nbytes == 0:
                return b"", dtype_name, [take, n_cols]
            start = data_start + s_off + int(row_offset) * n_cols * elem_bytes
            if start + nbytes > data_start + e_off:
                raise RuntimeError(f"Slice range exceeds tensor data_offsets in {shard_path}")
            f.seek(start)
            raw = f.read(nbytes)
            if len(raw) < nbytes:
                raise RuntimeError(f"Truncated tensor payload in {shard_path}: {len(raw)} < {nbytes}")
            return raw, dtype_name, [take, n_cols]

    def is_tensor_mlx_quantized(self, key: str) -> bool:
        """Check whether THIS specific local tensor is stored as an MLX non-floating affine triplet."""
        if not key.endswith(".weight") or key not in self.weight_map:
            return False
        base = key[:-7]
        if f"{base}.scales" not in self.weight_map or f"{base}.biases" not in self.weight_map:
            return False
        shard_path = self.weight_map[key]
        hdr = self._get_header(shard_path)
        info = hdr.get(key)
        return isinstance(info, dict) and info.get("dtype") in ("U32", "I32")

    def read_dtypes(self) -> dict[str, int]:
        """Count tensor dtypes across all local shards by reading only safetensors headers."""
        counts: dict[str, int] = {}
        for shard_path in sorted(set(self.weight_map.values())):
            hdr = self._get_header(shard_path)
            for k, v in hdr.items():
                if k != "__metadata__" and isinstance(v, dict) and "dtype" in v:
                    dt = str(v["dtype"])
                    counts[dt] = counts.get(dt, 0) + 1
        return counts

    def read_tensor_row(self, key: str, row_idx: int) -> torch.Tensor:
        """Read a single row of a 2D tensor directly from a local shard (unpacked if MLX)."""
        from safetensors import safe_open

        if key not in self.weight_map:
            raise KeyError(f"Tensor {key!r} not found in local store {self.root}")
        shard_path = self.weight_map[key]
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            row = f.get_slice(key)[row_idx].detach().cpu()

        if not row.is_floating_point() and key.endswith(".weight"):
            base = key[:-7]
            sk, bk = f"{base}.scales", f"{base}.biases"
            if sk in self.weight_map and bk in self.weight_map:
                with safe_open(str(self.weight_map[sk]), framework="pt", device="cpu") as fs:
                    sc = fs.get_slice(sk)[row_idx].detach().cpu()
                with safe_open(str(self.weight_map[bk]), framework="pt", device="cpu") as fb:
                    bi = fb.get_slice(bk)[row_idx].detach().cpu()
                bits, gs = _mlx_quant_params(self.config)
                row = dequantize_mlx_affine(row, sc, bi, bits=bits, group_size=gs)
        return row.float()

    def read_tensor_rows(
        self,
        key: str,
        n_rows: int,
        row_offset: int = 0,
        *,
        preserve_f64: bool = False,
    ) -> torch.Tensor:
        """Read up to ``n_rows`` rows starting at ``row_offset`` from a local shard (unpacked if MLX)."""
        from safetensors import safe_open

        if row_offset < 0:
            raise ValueError(f"row_offset must be >= 0, got {row_offset}")
        if key not in self.weight_map:
            raise KeyError(f"Tensor {key!r} not found in local store {self.root}")
        shard_path = self.weight_map[key]
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            sl = f.get_slice(key)
            shape = list(sl.get_shape())
            total_rows = int(shape[0])
            n_cols = int(shape[1]) if len(shape) > 1 else 0
            if row_offset >= total_rows or n_rows <= 0:
                return torch.empty((0, n_cols), dtype=torch.float32)
            take = min(int(n_rows), total_rows - int(row_offset))
            rows = sl[row_offset : row_offset + take].detach().cpu()

        if rows.shape[0] > 0 and not rows.is_floating_point() and key.endswith(".weight"):
            base = key[:-7]
            sk, bk = f"{base}.scales", f"{base}.biases"
            if sk in self.weight_map and bk in self.weight_map:
                with safe_open(str(self.weight_map[sk]), framework="pt", device="cpu") as fs:
                    sc = fs.get_slice(sk)[row_offset : row_offset + take].detach().cpu()
                with safe_open(str(self.weight_map[bk]), framework="pt", device="cpu") as fb:
                    bi = fb.get_slice(bk)[row_offset : row_offset + take].detach().cpu()
                bits, gs = _mlx_quant_params(self.config)
                rows = dequantize_mlx_affine(rows, sc, bi, bits=bits, group_size=gs)
        if preserve_f64 and rows.dtype == torch.float64:
            return rows.clone()
        return rows.float()

    def load_tensors(
        self,
        keys: list[str] | None = None,
        unpack_mlx: bool = True,
        unpack_awq: bool = True,
    ) -> dict[str, torch.Tensor]:
        from safetensors import safe_open

        requested = self.tensor_names if keys is None else list(keys)
        wanted: list[str] = []
        awq_requests: list[tuple[str, str, str, str]] = []
        for k in requested:
            # Prioritize packed AWQ triplet over any coexisting shadowing '.weight' tensor!
            if unpack_awq and keys is not None and self.is_awq_quantized and k.endswith(".weight"):
                triplet = self.resolve_awq_triplet(k)
                if triplet is not None:
                    awq_requests.append((k, triplet[0], triplet[1], triplet[2]))
                    continue
            if k in self.weight_map:
                wanted.append(k)

        # Include companion MLX scales/biases when unpacking
        load_set = set(wanted)
        if unpack_mlx and self.is_mlx_quantized:
            for k in list(load_set):
                if k.endswith(".weight"):
                    base = k[:-7]
                    if f"{base}.scales" in self.weight_map and f"{base}.biases" in self.weight_map:
                        load_set.add(f"{base}.scales")
                        load_set.add(f"{base}.biases")
        for _, qw_k, qz_k, sc_k in awq_requests:
            load_set.add(qw_k)
            load_set.add(qz_k)
            load_set.add(sc_k)

        by_shard: dict[Path, list[str]] = {}
        for k in load_set:
            by_shard.setdefault(self.weight_map[k], []).append(k)

        raw: dict[str, torch.Tensor] = {}
        for shard_path, skeys in by_shard.items():
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                for k in skeys:
                    raw[k] = f.get_tensor(k)

        if unpack_mlx and is_mlx_quantized_keys(list(raw.keys())):
            bits, gs = _mlx_quant_params(self.config)
            raw = dequantize_mlx_state_dict(raw, bits=bits, group_size=gs)

        out = {k: raw[k] for k in wanted if k in raw}
        if awq_requests:
            awq_bits, awq_gs, awq_ver = awq_quant_params(self.config)
            if awq_bits != 4 or awq_ver != "gemm":
                raise ValueError(
                    f"Unsupported AWQ quantization format (bits={awq_bits}, version={awq_ver!r}); only 4-bit GEMM is supported"
                )
            for req_k, qw_k, qz_k, sc_k in awq_requests:
                out[req_k] = dequantize_awq_gemm(raw[qw_k], raw[qz_k], raw[sc_k], group_size=awq_gs)
        return out

    def save_patched(self, patched_tensors: dict[str, torch.Tensor], output_path: str | Path) -> Path:
        """Write patched tensors to ``output_path``, rewriting only modified shards for directories."""
        import shutil
        from safetensors.torch import load_file, save_file

        out = Path(output_path)
        if not self.is_dir:
            out.parent.mkdir(parents=True, exist_ok=True)
            sd = load_file(str(self.root))
            for k, new_v in patched_tensors.items():
                if k in sd:
                    sd[k] = new_v.detach().cpu().to(dtype=sd[k].dtype).contiguous()
            save_file(sd, str(out))
            return out

        out.mkdir(parents=True, exist_ok=True)
        modified_shards: dict[Path, dict[str, torch.Tensor]] = {}
        for k, new_v in patched_tensors.items():
            if k in self.weight_map:
                modified_shards.setdefault(self.weight_map[k], {})[k] = new_v

        for item in self.root.iterdir():
            if not item.is_file():
                continue
            dst = out / item.name
            if item in modified_shards:
                sd = load_file(str(item))
                for k, new_v in modified_shards[item].items():
                    if k in sd:
                        sd[k] = new_v.detach().cpu().to(dtype=sd[k].dtype).contiguous()
                save_file(sd, str(dst))
            else:
                if dst.resolve() != item.resolve():
                    shutil.copy2(item, dst)
        return out


def open_local_safetensors(path: str | Path) -> LocalSafetensorsStore:
    """Open a local ``.safetensors`` file or HF model directory (single or sharded)."""
    from safetensors import safe_open

    p = Path(path)
    if p.is_file():
        with safe_open(str(p), framework="pt", device="cpu") as f:
            wmap = {k: p for k in f.keys()}
        cfg: dict[str, Any] = {}
        if (p.parent / "config.json").is_file():
            try:
                cfg = json.loads((p.parent / "config.json").read_text())
            except Exception:
                pass
        return LocalSafetensorsStore(root=p, is_dir=False, is_sharded=False, weight_map=wmap, config=cfg)

    if not p.is_dir():
        raise FileNotFoundError(f"Checkpoint path not found: {p}")

    cfg = {}
    if (p / "config.json").is_file():
        try:
            cfg = json.loads((p / "config.json").read_text())
        except Exception:
            pass

    idx_path = p / "model.safetensors.index.json"
    if idx_path.is_file():
        idx = json.loads(idx_path.read_text())
        wmap = {k: p / fname for k, fname in idx["weight_map"].items()}
        return LocalSafetensorsStore(root=p, is_dir=True, is_sharded=True, weight_map=wmap, config=cfg)

    single = p / "model.safetensors"
    if not single.is_file():
        cands = sorted(p.glob("*.safetensors"))
        if not cands:
            raise FileNotFoundError(f"No .safetensors files found in directory: {p}")
        single = cands[0]
    with safe_open(str(single), framework="pt", device="cpu") as f:
        wmap = {k: single for k in f.keys()}
    return LocalSafetensorsStore(root=p, is_dir=True, is_sharded=False, weight_map=wmap, config=cfg)
