"""Zero-prompt, 4-bit/2-bit/merge-proof 64-bit cryptographic model weight signing & verification.

Embeds a deterministic 64-bit HMAC-SHA256 spread-spectrum CDMA signature into selected
attention ``o_proj`` matrices at an ultra-stealth perturbation budget (default ``0.5%`` L2,
causing negligible perplexity drift and ~0 Theta KL shift).

Verification requires ZERO prompts, ZERO inference, and ZERO base model, and works across:
- Local ``.safetensors`` (single file or sharded HF directory), MLX 2/4/8-bit, and ``.gguf`` / Ollama blobs
- Remote Hugging Face Safetensors, MLX 2/4/8-bit, and GGUF (``Q4_K_M``, ``Q5_K_M``, ``Q6_K``,
  ``Q8_0``, ``Q4_0``, ``BF16``, ``F16``) streamed directly into RAM via HTTP ``Range`` (0 disk shards).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import math
from pathlib import Path
import re
import time
from typing import Any
import urllib.error

import numpy as np
import torch

from .remote import (
    SUPPORTED_GGUF_TYPES,
    fetch_gguf_tensor_remote,
    gguf_to_hf_key,
    infer_num_layers,
    open_hf_safetensors,
    open_local_safetensors,
    parse_gguf_local,
    parse_gguf_remote,
    pick_default_gguf_file,
    read_gguf_tensor_local,
    stream_hf_tensors,
)


@dataclass
class SignReport:
    source: str
    output_path: str
    owner: str
    n_bits: int
    strength: float
    signed_keys: list[str]
    total_params_signed: int
    max_abs_delta: float
    elapsed_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "output_path": self.output_path,
            "owner": self.owner,
            "n_bits": self.n_bits,
            "strength": self.strength,
            "signed_keys": self.signed_keys,
            "total_params_signed": self.total_params_signed,
            "max_abs_delta": round(self.max_abs_delta, 6),
            "elapsed_s": round(self.elapsed_s, 2),
        }


@dataclass
class VerifyReport:
    target: str
    format: str
    owner: str
    verified: bool
    bits_correct: int
    n_bits: int
    bit_acc_pct: float
    combined_z: float
    p_value: float
    z_threshold: float
    keys_checked: list[str]
    total_params_checked: int
    streamed_mb: float
    elapsed_s: float
    per_key: list[dict[str, Any]] = field(default_factory=list)
    resolved_commit: str | None = None
    coverage: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "resolved_commit": self.resolved_commit,
            "format": self.format,
            "owner": self.owner,
            "verified": self.verified,
            "bits_correct": f"{self.bits_correct}/{self.n_bits}",
            "bit_acc_pct": round(self.bit_acc_pct, 1),
            "combined_z": round(self.combined_z, 2),
            "p_value": float(f"{self.p_value:.3e}"),
            "z_threshold": self.z_threshold,
            "keys_checked": self.keys_checked,
            "total_params_checked": self.total_params_checked,
            "coverage": self.coverage,
            "streamed_mb": round(self.streamed_mb, 2),
            "elapsed_s": round(self.elapsed_s, 2),
            "per_key": self.per_key,
        }


def derive_owner_bits(owner: str, key: str, n_bits: int = 64) -> np.ndarray:
    """Derive a deterministic bipolar message in ``{-1.0, +1.0}`` via HMAC-SHA256."""
    if n_bits % 8 != 0 or not (8 <= n_bits <= 256):
        raise ValueError("n_bits must be a multiple of 8 between 8 and 256")
    digest = hmac.new(key.encode("utf-8"), f"weight-mri:v1:msg:{owner}".encode("utf-8"), hashlib.sha256).digest()
    bits = np.unpackbits(np.frombuffer(digest[: n_bits // 8], dtype=np.uint8))
    return (bits.astype(np.float32) * 2.0) - 1.0


def derive_tensor_seed(key: str, canonical_name: str, owner: str = "") -> int:
    """Derive a deterministic 63-bit carrier PRNG seed bound to ``(key, owner, canonical_name)``."""
    digest = hmac.new(
        key.encode("utf-8"),
        f"weight-mri:v1:carrier:{owner}:{canonical_name}".encode("utf-8"),
        hashlib.sha256,
    ).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


_O_PROJ_LAYER_RE = re.compile(
    r"(?:^|\.)(?:layers|h)\.(\d+)\.(?:self_attn\.o_proj|attention\.wo|self_attn\.out_proj|self_attn\.dense|attention\.dense|attn\.c_proj)\.weight$"
)
_NON_LLM_TOWER_TOKENS = ("vision_tower", "vision_model", "visual.", "audio_tower", "audio_model", "mm_projector")


def canonicalize_o_proj_key(name: str) -> str:
    """Normalize GGUF or wrapper attention output keys to ``model.layers.{L}.self_attn.o_proj.weight``."""
    low = name.lower()
    if any(tok in low for tok in _NON_LLM_TOWER_TOKENS):
        return name
    hf = gguf_to_hf_key(name)
    m = _O_PROJ_LAYER_RE.search(hf)
    if m:
        return f"model.layers.{int(m.group(1))}.self_attn.o_proj.weight"
    return hf


def select_default_sign_layers(n_layers: int) -> list[int]:
    """Deterministically pick interior ``o_proj`` layer indices from ``n_layers`` alone."""
    if n_layers <= 0:
        return []
    if n_layers >= 28:
        # 7B–80B models: 2 o_proj layers (~33M–134M params) -> huge SNR at 0.5% L2
        return sorted({n_layers // 2, min((5 * n_layers) // 8, n_layers - 1)})
    if n_layers >= 8:
        # 0.5B–3B models: 4 o_proj layers (~3M–16M params)
        mid = n_layers // 2
        return sorted({max(0, mid - 1), mid, min(n_layers - 1, mid + 1), min(n_layers - 1, mid + 2)})
    return list(range(n_layers))


def _available_o_proj_map(tensor_names: list[str]) -> dict[int, tuple[str, str]]:
    """Return ``layer_idx -> (actual_key, canonical_key)`` for all attention output projections."""
    out: dict[int, tuple[str, str]] = {}
    for k in tensor_names:
        ck = canonicalize_o_proj_key(k)
        m = re.match(r"^model\.layers\.(\d+)\.self_attn\.o_proj\.weight$", ck)
        if m:
            L = int(m.group(1))
            if L not in out:
                out[L] = (k, ck)
    return out


def _select_sign_layers_for_keys(tensor_names: list[str], n_layers: int) -> list[int]:
    """Pick deterministic sign layers; falls back to available ``o_proj`` layers on hybrid models."""
    avail = _available_o_proj_map(tensor_names)
    if not avail:
        return []
    ideal = select_default_sign_layers(n_layers)
    if ideal and all(L in avail for L in ideal):
        return ideal
    # Hybrid linear/full-attention models (e.g. Qwen3-Next / Jamba / Nemotron-H):
    # deterministically pick from the sorted available full-attention layers.
    ls = sorted(avail.keys())
    want = 2 if n_layers >= 28 else min(4, len(ls))
    if len(ls) <= want:
        return ls
    if want == 2:
        return sorted({ls[len(ls) // 2], ls[min((5 * len(ls)) // 8, len(ls) - 1)]})
    mid = len(ls) // 2
    return sorted({ls[max(0, mid - 1)], ls[mid], ls[min(len(ls) - 1, mid + 1)], ls[min(len(ls) - 1, mid + 2)]})


def sign_tensor(
    tensor: torch.Tensor,
    key: str,
    owner: str,
    canonical_name: str,
    strength: float = 0.005,
    n_bits: int = 64,
    chunk_size: int = 4_194_304,
) -> tuple[torch.Tensor, float]:
    """Embed a 64-bit spread-spectrum CDMA signature into one weight tensor (chunked low-RAM)."""
    wf = tensor.detach().cpu().float().contiguous()
    flat = wf.view(-1)
    numel = flat.numel()
    w_norm = float(flat.norm().item())
    if w_norm < 1e-12:
        raise ValueError(f"Cannot sign all-zero tensor {canonical_name!r}")

    msg = derive_owner_bits(owner, key, n_bits=n_bits)
    msg_t = torch.from_numpy(msg)
    seed = derive_tensor_seed(key, canonical_name, owner=owner)

    delta = torch.empty(numel, dtype=torch.float32)
    g = torch.Generator(device="cpu").manual_seed(seed)
    for start in range(0, numel, chunk_size):
        end = min(start + chunk_size, numel)
        raw = torch.randint(0, 2, (n_bits, end - start), generator=g, dtype=torch.int8)
        K_chunk = (raw.float() * 2.0) - 1.0
        delta[start:end] = msg_t @ K_chunk

    scale = (strength * w_norm) / (float(delta.norm().item()) + 1e-12)
    delta.mul_(scale)
    max_abs = float(delta.abs().max().item())
    signed = (flat + delta).view(tensor.shape).to(dtype=tensor.dtype)
    return signed, max_abs


def _tensor_cdma_dots(
    tensor: torch.Tensor,
    key: str,
    owner: str,
    canonical_name: str,
    n_bits: int = 64,
    chunk_size: int = 4_194_304,
) -> tuple[np.ndarray, float, int]:
    """Compute raw per-bit correlations ``K_b . v_centered`` for one tensor (chunked low-RAM)."""
    v = tensor.detach().cpu().float().contiguous().view(-1)
    v = v - v.mean()
    v_norm_sq = float(torch.dot(v.double(), v.double()).item())
    numel = v.numel()
    seed = derive_tensor_seed(key, canonical_name, owner=owner)

    dots = torch.zeros(n_bits, dtype=torch.float64)
    g = torch.Generator(device="cpu").manual_seed(seed)
    for start in range(0, numel, chunk_size):
        end = min(start + chunk_size, numel)
        raw = torch.randint(0, 2, (n_bits, end - start), generator=g, dtype=torch.int8)
        K_chunk = (raw.float() * 2.0) - 1.0
        dots += (K_chunk @ v[start:end]).double()
    return dots.numpy(), v_norm_sq, numel


def _build_verify_coverage(
    keys_checked: list[str],
    *,
    total_layers: int,
    streamed_mb: float,
    requested_layers: list[int] | None = None,
) -> dict[str, Any]:
    pat = re.compile(r"(?:^|\.)(?:layers|blk|h)\.(\d+)\.")
    sampled_layers = sorted({int(m.group(1)) for k in keys_checked if (m := pat.search(k))})
    warnings: list[str] = []
    if requested_layers is not None:
        missing_ls = sorted(set(requested_layers) - set(sampled_layers))
        if missing_ls:
            warnings.append(f"Requested layer(s) not found or unsupported in checkpoint: {missing_ls}")
    return {
        "sampled_layers": sampled_layers,
        "total_layers": total_layers,
        "sampled_channels": ["o_proj"] if sampled_layers else list(keys_checked),
        "unsampled_channels": ["q_proj", "k_proj", "v_proj", "mlp", "lm_head"],
        "streamed_mb": round(streamed_mb, 2),
        "warnings": warnings,
    }


def verify_tensors(
    tensors_by_canonical: dict[str, torch.Tensor],
    key: str,
    owner: str,
    n_bits: int = 64,
    z_threshold: float = 6.0,
    target_label: str = "tensors",
    fmt: str = "memory",
    streamed_mb: float = 0.0,
    elapsed_s: float = 0.0,
    resolved_commit: str | None = None,
    total_layers: int = 0,
    requested_layers: list[int] | None = None,
) -> VerifyReport:
    """Verify a 64-bit spread-spectrum owner signature across one or more tensors (zero base model)."""
    if not tensors_by_canonical:
        raise ValueError("No tensors supplied for watermark verification")

    msg = derive_owner_bits(owner, key, n_bits=n_bits)
    total_dots = np.zeros(n_bits, dtype=np.float64)
    total_norm_sq = 0.0
    total_numel = 0
    per_key: list[dict[str, Any]] = []

    for cname in sorted(tensors_by_canonical.keys()):
        ten = tensors_by_canonical[cname]
        dots, norm_sq, numel = _tensor_cdma_dots(ten, key=key, owner=owner, canonical_name=cname, n_bits=n_bits)
        total_dots += dots
        total_norm_sq += norm_sq
        total_numel += numel

        # Per-tensor diagnostic score
        t_denom = math.sqrt(max(norm_sq, 1e-24)) * math.sqrt(numel)
        t_corrs = dots / t_denom
        t_bits = int(np.sum(np.where(t_corrs >= 0.0, 1.0, -1.0) == msg))
        t_z = float((t_corrs * msg * math.sqrt(numel)).sum() / math.sqrt(n_bits))
        per_key.append(
            {
                "key": cname,
                "shape": list(ten.shape),
                "bits_correct": f"{t_bits}/{n_bits}",
                "z": round(t_z, 2),
            }
        )

    denom = math.sqrt(max(total_norm_sq, 1e-24)) * math.sqrt(total_numel)
    corrs = total_dots / denom
    pred = np.where(corrs >= 0.0, 1.0, -1.0)
    bits_correct = int(np.sum(pred == msg))
    bit_acc_pct = 100.0 * bits_correct / n_bits
    z_per_bit = (corrs * msg) * math.sqrt(total_numel)
    combined_z = float(z_per_bit.sum() / math.sqrt(n_bits))
    # One-sided normal tail p-value
    p_val = 0.5 * math.erfc(combined_z / math.sqrt(2.0)) if combined_z > -10 else 1.0

    keys_sorted = sorted(tensors_by_canonical.keys())
    return VerifyReport(
        target=target_label,
        format=fmt,
        owner=owner,
        verified=bool(combined_z >= z_threshold and bits_correct >= int(math.ceil(0.625 * n_bits))),
        bits_correct=bits_correct,
        n_bits=n_bits,
        bit_acc_pct=bit_acc_pct,
        combined_z=combined_z,
        p_value=p_val,
        z_threshold=z_threshold,
        keys_checked=keys_sorted,
        total_params_checked=total_numel,
        streamed_mb=streamed_mb,
        elapsed_s=elapsed_s,
        per_key=per_key,
        resolved_commit=resolved_commit,
        coverage=_build_verify_coverage(
            keys_sorted,
            total_layers=total_layers,
            streamed_mb=streamed_mb,
            requested_layers=requested_layers,
        ),
    )


def _match_local_o_proj_keys(tensor_names: list[str], layers: list[int]) -> list[tuple[str, str]]:
    """Map requested layer numbers to ``(actual_key, canonical_key)`` pairs."""
    by_canonical = {canonicalize_o_proj_key(k): k for k in tensor_names}
    matched: list[tuple[str, str]] = []
    for L in layers:
        ck = f"model.layers.{L}.self_attn.o_proj.weight"
        if ck in by_canonical:
            matched.append((by_canonical[ck], ck))
    return matched


def sign_checkpoint(
    input_path: str | Path,
    output_path: str | Path,
    key: str,
    owner: str,
    strength: float = 0.005,
    n_bits: int = 64,
    layers: list[int] | None = None,
) -> SignReport:
    """Sign a local ``.safetensors`` file or sharded HF model directory."""
    t0 = time.time()
    store = open_local_safetensors(input_path)
    if store.is_mlx_quantized:
        raise ValueError("Sign unquantized safetensors weights BEFORE quantizing to MLX/GGUF.")

    n_layers = infer_num_layers(store.tensor_names, config=store.config)
    target_layers = (
        sorted(set(layers)) if layers is not None else _select_sign_layers_for_keys(store.tensor_names, n_layers)
    )
    matched = _match_local_o_proj_keys(store.tensor_names, target_layers)
    if not matched:
        # Fallback for non-transformer / custom single-file checkpoints: sign largest 2D weight
        all_t = store.load_tensors(unpack_mlx=False)
        twod = sorted(
            [(k, v) for k, v in all_t.items() if v.ndim == 2 and v.is_floating_point()],
            key=lambda kv: -kv[1].numel(),
        )
        if not twod:
            raise RuntimeError(f"No 2D floating-point weight tensors found in {input_path}")
        matched = [(twod[0][0], twod[0][0])]

    actual_keys = [a for a, _ in matched]
    loaded = store.load_tensors(actual_keys, unpack_mlx=False)

    patched: dict[str, torch.Tensor] = {}
    max_abs_all = 0.0
    total_params = 0
    for actual, canonical in matched:
        signed_w, mabs = sign_tensor(
            loaded[actual],
            key=key,
            owner=owner,
            canonical_name=canonical,
            strength=strength,
            n_bits=n_bits,
        )
        patched[actual] = signed_w
        max_abs_all = max(max_abs_all, mabs)
        total_params += int(loaded[actual].numel())

    out = store.save_patched(patched, output_path)
    return SignReport(
        source=str(input_path),
        output_path=str(out),
        owner=owner,
        n_bits=n_bits,
        strength=strength,
        signed_keys=[c for _, c in matched],
        total_params_signed=total_params,
        max_abs_delta=max_abs_all,
        elapsed_s=time.time() - t0,
    )


def _is_local_gguf_file(p: Path) -> bool:
    if not p.is_file():
        return False
    if p.suffix.lower() == ".gguf":
        return True
    try:
        with p.open("rb") as f:
            return f.read(4) == b"GGUF"
    except OSError:
        return False


def verify_local(
    path: str | Path,
    key: str,
    owner: str,
    n_bits: int = 64,
    z_threshold: float = 6.0,
    layers: list[int] | None = None,
) -> VerifyReport:
    """Verify a 64-bit owner signature on a local Safetensors, MLX, or GGUF/Ollama file."""
    t0 = time.time()
    p = Path(path)

    if _is_local_gguf_file(p):
        parsed = parse_gguf_local(p)
        gkeys = list(parsed["tensors"].keys())
        n_layers = infer_num_layers(gkeys, gguf_meta=parsed["meta"])
        target_layers = sorted(set(layers)) if layers is not None else _select_sign_layers_for_keys(gkeys, n_layers)
        tensors_c: dict[str, torch.Tensor] = {}
        total_mb = 0.0
        for L in target_layers:
            gkey = f"blk.{L}.attn_output.weight"
            if gkey not in parsed["tensors"]:
                continue
            _, tt, _ = parsed["tensors"][gkey]
            if tt not in SUPPORTED_GGUF_TYPES:
                continue
            ten, mb = read_gguf_tensor_local(parsed, gkey)
            tensors_c[f"model.layers.{L}.self_attn.o_proj.weight"] = ten
            total_mb += mb
        if not tensors_c:
            raise RuntimeError(f"No decodable attn_output tensors found for layers {target_layers} in {p}")
        return verify_tensors(
            tensors_c,
            key=key,
            owner=owner,
            n_bits=n_bits,
            z_threshold=z_threshold,
            target_label=str(p),
            fmt="gguf_local",
            streamed_mb=total_mb,
            elapsed_s=time.time() - t0,
            total_layers=n_layers,
            requested_layers=layers,
        )

    store = open_local_safetensors(p)
    n_layers = infer_num_layers(store.tensor_names, config=store.config)
    target_layers = (
        sorted(set(layers)) if layers is not None else _select_sign_layers_for_keys(store.tensor_names, n_layers)
    )
    matched = _match_local_o_proj_keys(store.tensor_names, target_layers)
    if not matched:
        all_t = store.load_tensors(unpack_mlx=True)
        twod = sorted(
            [(k, v) for k, v in all_t.items() if v.ndim == 2 and v.is_floating_point()],
            key=lambda kv: -kv[1].numel(),
        )
        if not twod:
            raise RuntimeError(f"No verifiable 2D weight tensors found in {p}")
        tensors_c = {twod[0][0]: twod[0][1]}
    else:
        loaded = store.load_tensors([a for a, _ in matched], unpack_mlx=True)
        tensors_c = {canonical: loaded[actual] for actual, canonical in matched if actual in loaded}

    fmt = "mlx_safetensors_local" if store.is_mlx_quantized else "safetensors_local"
    return verify_tensors(
        tensors_c,
        key=key,
        owner=owner,
        n_bits=n_bits,
        z_threshold=z_threshold,
        target_label=str(p),
        fmt=fmt,
        streamed_mb=0.0,
        elapsed_s=time.time() - t0,
        resolved_commit=store.resolved_commit,
        total_layers=n_layers,
        requested_layers=layers,
    )


def verify_hf(
    repo_id: str,
    key: str,
    owner: str,
    gguf_file: str | None = None,
    prefix: str = "",
    revision: str = "main",
    n_bits: int = 64,
    z_threshold: float = 6.0,
    layers: list[int] | None = None,
) -> VerifyReport:
    """Zero-download verification of a 64-bit signature straight off Hugging Face (Safetensors/MLX/GGUF)."""
    t0 = time.time()
    is_gguf = gguf_file is not None
    idx = None
    if not is_gguf:
        try:
            idx = open_hf_safetensors(repo_id, revision=revision, prefix=prefix)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                is_gguf = True
            else:
                raise
        except (FileNotFoundError, KeyError):
            is_gguf = True

    tensors_c: dict[str, torch.Tensor] = {}
    total_mb = 0.0
    fmt = "safetensors_remote"
    resolved_commit: str | None = None
    n_layers = 0

    if is_gguf:
        gname = gguf_file or pick_default_gguf_file(repo_id, revision=revision)
        parsed = parse_gguf_remote(repo_id, gname, revision=revision)
        resolved_commit = parsed.get("resolved_commit")
        gkeys = list(parsed["tensors"].keys())
        n_layers = infer_num_layers(gkeys, gguf_meta=parsed["meta"])
        target_layers = sorted(set(layers)) if layers is not None else _select_sign_layers_for_keys(gkeys, n_layers)
        for L in target_layers:
            gkey = f"blk.{L}.attn_output.weight"
            if gkey not in parsed["tensors"]:
                continue
            _, tt, _ = parsed["tensors"][gkey]
            if tt not in SUPPORTED_GGUF_TYPES:
                continue
            ten, mb = fetch_gguf_tensor_remote(parsed, gkey)
            tensors_c[f"model.layers.{L}.self_attn.o_proj.weight"] = ten
            total_mb += mb
        resolved_commit = parsed.get("resolved_commit")
        fmt = f"gguf_remote ({gname})"
    else:
        assert idx is not None
        n_layers = infer_num_layers(idx.tensor_names, config=idx.config)
        target_layers = (
            sorted(set(layers)) if layers is not None else _select_sign_layers_for_keys(idx.tensor_names, n_layers)
        )
        matched = _match_local_o_proj_keys(idx.tensor_names, target_layers)
        req_keys = [actual for actual, _ in matched]
        fetched, total_mb, _ = stream_hf_tensors(repo_id, req_keys, revision=revision, prefix=prefix, index=idx)
        resolved_commit = idx.resolved_commit
        for actual, canonical in matched:
            if actual in fetched:
                tensors_c[canonical] = fetched[actual]
        if idx.is_mlx_quantized:
            fmt = "mlx_safetensors_remote"

    if not tensors_c:
        raise RuntimeError(f"Could not stream any verifiable o_proj tensors from {repo_id}")

    return verify_tensors(
        tensors_c,
        key=key,
        owner=owner,
        n_bits=n_bits,
        z_threshold=z_threshold,
        target_label=repo_id,
        fmt=fmt,
        streamed_mb=total_mb,
        elapsed_s=time.time() - t0,
        resolved_commit=resolved_commit,
        total_layers=n_layers,
        requested_layers=layers,
    )
