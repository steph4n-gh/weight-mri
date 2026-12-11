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
import time
import urllib.error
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
    headers = {"User-Agent": "weight-mri/0.4"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if extra:
        headers.update(extra)
    return headers


def _urlopen_with_retry(req: urllib.request.Request, timeout: int, retries: int = 2) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (TimeoutError, urllib.error.URLError, OSError) as exc:
            # Do not retry HTTP 4xx client errors (401/403/404)
            if isinstance(exc, urllib.error.HTTPError) and 400 <= exc.code < 500:
                raise
            last_err = exc
            if attempt < retries:
                time.sleep(1.0 * (attempt + 1))
    assert last_err is not None
    raise last_err


def http_get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers=_hf_headers())
    return _urlopen_with_retry(req, timeout=timeout)


_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)


def http_range(url: str, start: int, end: int, timeout: int = 120, retries: int = 2) -> bytes:
    if start < 0 or end < start:
        raise ValueError(f"Invalid HTTP byte range: start={start}, end={end}")
    max_expected = end - start + 1
    req = urllib.request.Request(url, headers=_hf_headers({"Range": f"bytes={start}-{end}"}))
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", None)
                if status is None and hasattr(resp, "getcode"):
                    status = resp.getcode()
                if status != 206:
                    raise RuntimeError(
                        f"Server ignored HTTP Range request (status={status}, expected 206 Partial Content) for {url}"
                    )

                headers = getattr(resp, "headers", None)
                cr = headers.get("Content-Range") if headers is not None else None
                expected_len = max_expected
                if cr:
                    m = _CONTENT_RANGE_RE.match(cr.strip())
                    if not m:
                        raise RuntimeError(f"Malformed Content-Range header {cr!r} for {url}")
                    r_start, r_end = int(m.group(1)), int(m.group(2))
                    if r_start != start or r_end < r_start or r_end > end:
                        raise RuntimeError(
                            f"Unexpected Content-Range {cr!r} for requested bytes={start}-{end} on {url}"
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
                return data
        except (TimeoutError, urllib.error.URLError, OSError) as exc:
            if isinstance(exc, urllib.error.HTTPError) and 400 <= exc.code < 500:
                raise
            last_err = exc
            if attempt < retries:
                time.sleep(1.0 * (attempt + 1))
    assert last_err is not None
    raise last_err


def parse_safetensors_header_bytes(header_bytes: bytes) -> dict[str, Any]:
    return json.loads(header_bytes.decode("utf-8"))


def decode_safetensors_tensor(raw: bytes, dtype_name: str, shape: list[int]) -> torch.Tensor:
    if dtype_name == "U32":
        arr = np.frombuffer(raw, dtype=np.uint32).reshape(shape).copy()
        return torch.from_numpy(arr.astype(np.int64))
    if dtype_name not in _ST_DTYPES:
        raise ValueError(f"Unsupported safetensors dtype: {dtype_name}")
    dt, _ = _ST_DTYPES[dtype_name]
    buf = bytearray(raw)
    return torch.frombuffer(buf, dtype=dt).reshape(shape).float().clone()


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
    sc = scales.detach().cpu().float().numpy() if isinstance(scales, torch.Tensor) else np.asarray(scales, dtype=np.float32)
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
    """Fetch and parse a remote GGUF header via HTTP Range (auto-retries up to 48 MB)."""
    url = f"https://huggingface.co/{repo_id}/resolve/{revision}/{filename}"
    for mb in (header_mb, max(header_mb * 2, 24), 48):
        buf = http_range(url, 0, mb * 1024 * 1024 - 1, timeout=120)
        try:
            parsed = parse_gguf_header_bytes(buf)
            parsed["url"] = url
            parsed["filename"] = filename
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
    tensor = _decode_gguf_bytes(raw, dims, ttype, n_blocks)
    return tensor, nbytes / (1024 * 1024)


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
    start = parsed["data_start"] + offset
    raw = http_range(parsed["url"], start, start + nbytes - 1, timeout=120)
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
    _shard_headers: dict[str, tuple[dict[str, Any], int]] = field(default_factory=dict, repr=False)

    @property
    def tensor_names(self) -> list[str]:
        return list(self.weight_map.keys())

    @property
    def is_mlx_quantized(self) -> bool:
        return is_mlx_quantized_keys(self.tensor_names)


def open_hf_safetensors(
    repo_id: str,
    revision: str = "main",
    prefix: str = "",
) -> RemoteSafetensorsIndex:
    """Read only the tiny JSON index/header of a Hugging Face safetensors repo (0 shards saved)."""
    base_url = f"https://huggingface.co/{repo_id}/resolve/{revision}"
    cfg: dict[str, Any] = {}
    for cfg_name in (f"{prefix}config.json", "config.json"):
        try:
            cfg = json.loads(http_get(f"{base_url}/{cfg_name}", timeout=15).decode("utf-8"))
            break
        except Exception:
            pass

    # Try sharded index first
    try:
        idx_raw = http_get(f"{base_url}/{prefix}model.safetensors.index.json", timeout=20)
        idx = json.loads(idx_raw.decode("utf-8"))
        wmap = {k: f"{prefix}{v}" for k, v in idx["weight_map"].items()}
        return RemoteSafetensorsIndex(
            repo_id=repo_id,
            revision=revision,
            prefix=prefix,
            is_sharded=True,
            weight_map=wmap,
            config=cfg,
        )
    except Exception:
        pass

    # Fallback: single model.safetensors file
    single_file = f"{prefix}model.safetensors"
    url = f"{base_url}/{single_file}"
    hdr_len = struct.unpack("<Q", http_range(url, 0, 7))[0]
    hdr = parse_safetensors_header_bytes(http_range(url, 8, 8 + hdr_len - 1))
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
    )


def _resolve_key(index: RemoteSafetensorsIndex, key: str) -> str | None:
    if key in index.weight_map:
        return key
    alt = key.removeprefix("model.") if key.startswith("model.") else f"model.{key}"
    if alt in index.weight_map:
        return alt
    # Handle multimodal wrappers such as model.language_model.layers.* (skip vision/audio towers)
    suffix = key.removeprefix("model.")
    for cand in index.weight_map:
        low = cand.lower()
        if any(tok in low for tok in ("vision_tower", "vision_model", "visual.", "audio_tower", "audio_model")):
            continue
        if cand.endswith(suffix):
            return cand
    return None


def _get_shard_header(idx: RemoteSafetensorsIndex, base_url: str, shard: str) -> tuple[dict[str, Any], int]:
    if not idx.is_sharded and idx.single_header is not None:
        return idx.single_header, idx.single_data_start
    if shard in idx._shard_headers:
        return idx._shard_headers[shard]
    url = f"{base_url}/{shard}"
    hdr_len = struct.unpack("<Q", http_range(url, 0, 7))[0]
    hdr = parse_safetensors_header_bytes(http_range(url, 8, 8 + hdr_len - 1))
    data_start = 8 + hdr_len
    idx._shard_headers[shard] = (hdr, data_start)
    return hdr, data_start


def _fetch_raw_safetensors_key(
    idx: RemoteSafetensorsIndex,
    base_url: str,
    actual_key: str,
) -> tuple[torch.Tensor, str, int]:
    shard = idx.weight_map[actual_key]
    hdr, data_start = _get_shard_header(idx, base_url, shard)
    info = hdr[actual_key]
    s, e = info["data_offsets"]
    raw = http_range(f"{base_url}/{shard}", data_start + s, data_start + e - 1)
    return decode_safetensors_tensor(raw, info["dtype"], info["shape"]), info["dtype"], len(raw)


def stream_hf_tensors(
    repo_id: str,
    keys: list[str],
    revision: str = "main",
    prefix: str = "",
    index: RemoteSafetensorsIndex | None = None,
) -> tuple[dict[str, torch.Tensor], float, float]:
    """Stream exact named tensors from a HF safetensors repo directly into RAM.

    Automatically unpacks MLX affine-quantized ``U32`` tensors (fetching matching
    ``.scales`` and ``.biases`` via HTTP Range) into float32.
    Returns ``(tensors_by_requested_key, total_mb_streamed, elapsed_seconds)``.
    """
    t0 = time.time()
    idx = index or open_hf_safetensors(repo_id, revision=revision, prefix=prefix)
    base_url = f"https://huggingface.co/{repo_id}/resolve/{revision}"
    mlx_bits, mlx_gs = _mlx_quant_params(idx.config)

    by_shard: dict[str, list[tuple[str, str]]] = {}
    for req_key in keys:
        actual = _resolve_key(idx, req_key)
        if actual is None:
            continue
        shard = idx.weight_map[actual]
        by_shard.setdefault(shard, []).append((req_key, actual))

    out: dict[str, torch.Tensor] = {}
    total_bytes = 0
    for shard, pairs in by_shard.items():
        hdr, data_start = _get_shard_header(idx, base_url, shard)
        url = f"{base_url}/{shard}"
        for req_key, actual in pairs:
            info = hdr[actual]
            s, e = info["data_offsets"]
            raw = http_range(url, data_start + s, data_start + e - 1)
            total_bytes += len(raw)
            ten = decode_safetensors_tensor(raw, info["dtype"], info["shape"])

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

    return out, total_bytes / (1024 * 1024), time.time() - t0


def _fetch_safetensors_row(
    idx: RemoteSafetensorsIndex,
    base_url: str,
    actual_key: str,
    row_idx: int,
) -> tuple[torch.Tensor, str]:
    shard = idx.weight_map[actual_key]
    hdr, data_start = _get_shard_header(idx, base_url, shard)
    info = hdr[actual_key]
    dtype_name = info["dtype"]
    elem_bytes = 4 if dtype_name == "U32" else _ST_DTYPES[dtype_name][1]
    n_rows, n_cols = info["shape"]
    if not (0 <= row_idx < n_rows):
        raise IndexError(f"row_idx={row_idx} out of range for vocab_size={n_rows}")
    row_start = data_start + info["data_offsets"][0] + row_idx * n_cols * elem_bytes
    raw = http_range(f"{base_url}/{shard}", row_start, row_start + n_cols * elem_bytes - 1)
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
    base_url = f"https://huggingface.co/{repo_id}/resolve/{revision}"
    actual = _resolve_key(idx, key)
    if actual is None:
        raise KeyError(f"Embedding tensor {key!r} not found in {repo_id}")

    row, dtype_name = _fetch_safetensors_row(idx, base_url, actual, row_idx)
    if dtype_name == "U32" and actual.endswith(".weight"):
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
) -> tuple[torch.Tensor, str, int]:
    shard = idx.weight_map[actual_key]
    hdr, data_start = _get_shard_header(idx, base_url, shard)
    info = hdr[actual_key]
    dtype_name = info["dtype"]
    elem_bytes = 4 if dtype_name == "U32" else _ST_DTYPES[dtype_name][1]
    total_rows, n_cols = info["shape"]
    take = min(max(int(n_rows), 1), int(total_rows))
    start = data_start + info["data_offsets"][0]
    nbytes = take * n_cols * elem_bytes
    raw = http_range(f"{base_url}/{shard}", start, start + nbytes - 1, timeout=timeout)
    return decode_safetensors_tensor(raw, dtype_name, [take, n_cols]), dtype_name, len(raw)


def stream_hf_embed_rows(
    repo_id: str,
    n_rows: int,
    key: str = "lm_head.weight",
    revision: str = "main",
    prefix: str = "",
    index: RemoteSafetensorsIndex | None = None,
    timeout: int = 120,
) -> tuple[torch.Tensor, float]:
    """Stream the first ``n_rows`` contiguous rows of a 2D HF safetensors/MLX tensor into RAM.

    Returns ``(tensor_float32, mb_streamed)``.
    """
    idx = index or open_hf_safetensors(repo_id, revision=revision, prefix=prefix)
    base_url = f"https://huggingface.co/{repo_id}/resolve/{revision}"
    actual = _resolve_key(idx, key)
    if actual is None:
        raise KeyError(f"Embedding tensor {key!r} not found in {repo_id}")

    rows, dtype_name, total_bytes = _fetch_safetensors_rows(idx, base_url, actual, n_rows, timeout=timeout)
    if dtype_name == "U32" and actual.endswith(".weight"):
        base = actual[:-7]
        sk, bk = f"{base}.scales", f"{base}.biases"
        if sk in idx.weight_map and bk in idx.weight_map:
            mlx_bits, mlx_gs = _mlx_quant_params(idx.config)
            sc, _, nb_s = _fetch_safetensors_rows(idx, base_url, sk, n_rows, timeout=timeout)
            bi, _, nb_b = _fetch_safetensors_rows(idx, base_url, bk, n_rows, timeout=timeout)
            total_bytes += nb_s + nb_b
            rows = dequantize_mlx_affine(rows, sc, bi, bits=mlx_bits, group_size=mlx_gs)
    return rows.float(), total_bytes / (1024 * 1024)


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
    diff = t_f - r_f
    max_abs = float(diff.abs().max().item())
    r_norm = float(r_f.double().norm().item())
    t_norm = float(t_f.double().norm().item())
    d_norm = float(diff.double().norm().item())
    rel_diff = d_norm / (r_norm + 1e-12)
    norm_ratio = t_norm / (r_norm + 1e-12)
    cos = float(
        torch.dot(t_f.double().flatten(), r_f.double().flatten()).item()
        / (t_norm * r_norm + 1e-12)
    )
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

    @property
    def tensor_names(self) -> list[str]:
        return list(self.weight_map.keys())

    @property
    def is_mlx_quantized(self) -> bool:
        return is_mlx_quantized_keys(self.tensor_names)

    def read_dtypes(self) -> dict[str, int]:
        """Count tensor dtypes across all local shards by reading only safetensors headers."""
        counts: dict[str, int] = {}
        for shard_path in sorted(set(self.weight_map.values())):
            with shard_path.open("rb") as f:
                hdr_len = struct.unpack("<Q", f.read(8))[0]
                hdr = parse_safetensors_header_bytes(f.read(hdr_len))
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

    def read_tensor_rows(self, key: str, n_rows: int) -> torch.Tensor:
        """Read the first ``n_rows`` rows of a 2D tensor directly from a local shard (unpacked if MLX)."""
        from safetensors import safe_open

        if key not in self.weight_map:
            raise KeyError(f"Tensor {key!r} not found in local store {self.root}")
        shard_path = self.weight_map[key]
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            sl = f.get_slice(key)
            total_rows = int(sl.get_shape()[0])
            take = min(max(int(n_rows), 1), total_rows)
            rows = sl[:take].detach().cpu()

        if not rows.is_floating_point() and key.endswith(".weight"):
            base = key[:-7]
            sk, bk = f"{base}.scales", f"{base}.biases"
            if sk in self.weight_map and bk in self.weight_map:
                with safe_open(str(self.weight_map[sk]), framework="pt", device="cpu") as fs:
                    sc = fs.get_slice(sk)[:take].detach().cpu()
                with safe_open(str(self.weight_map[bk]), framework="pt", device="cpu") as fb:
                    bi = fb.get_slice(bk)[:take].detach().cpu()
                bits, gs = _mlx_quant_params(self.config)
                rows = dequantize_mlx_affine(rows, sc, bi, bits=bits, group_size=gs)
        return rows.float()

    def load_tensors(self, keys: list[str] | None = None, unpack_mlx: bool = True) -> dict[str, torch.Tensor]:
        from safetensors import safe_open

        wanted = self.tensor_names if keys is None else [k for k in keys if k in self.weight_map]
        # Include companion MLX scales/biases when unpacking
        load_set = set(wanted)
        if unpack_mlx and self.is_mlx_quantized:
            for k in list(load_set):
                if k.endswith(".weight"):
                    base = k[:-7]
                    if f"{base}.scales" in self.weight_map and f"{base}.biases" in self.weight_map:
                        load_set.add(f"{base}.scales")
                        load_set.add(f"{base}.biases")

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
        return {k: raw[k] for k in wanted if k in raw}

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
