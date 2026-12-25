"""Weight MRI v0.6.0 — Checkpoint Archaeology: zero-download structural & precision forensics.

Four lightweight (~0.05–40 MB) static weight-physics instruments operating over commit-pinned
Hugging Face HTTP Range streams or local safetensors/GGUF checkpoints:

1. Layer-Assembly Tomography (``anatomy_hf``):
   Blindly detects depth-upscaling, Frankenmerges, cloned layer bands, and interior suture seams
   from per-layer RMSNorm/LayerNorm vectors (~0.5–4 MB), and optionally reconstructs exact
   parent layer recipes (e.g. ``parent[0..23] + parent[8..31]``) with ``--vs``.

2. Weight-Space Crystallography (``crystal_hf``):
   Detects precision laundering (4-bit GGUF/MLX or blockwise-128 FP8 dequantized and re-saved as
   BF16/F16/F32) via non-zero contiguous-block lattice cardinality (``u32``/``u64``), with sparsity
   and degeneracy guards plus honest BF16 tie-to-even rounding parity.

3. AWQ Calibration-Scale Recovery & Gauge De-Folding (``awq_audit_hf``):
   Recovers AutoAWQ's hidden per-channel calibration scale vector ``s_hat = gamma_parent / gamma_awq``
   from 7 KB ``input_layernorm`` weights, validates it against held-out unpacked Q/K/V projections,
   undoes the 30–55% apparent gauge drift, optionally correlates with a public ``.imatrix``, and
   fingerprints rival AWQ uploaders directly from ~21–47 KB of RMSNorm weights.

4. Dead-Row Attenuation Chronometer (``chronometer_hf``):
   Exploits inactive/rare tail embedding rows to prove shared initialization via exact frozen rows
   or held-out BF16 ULP prediction under a single scalar AdamW decay factor ``g ≈ Π(1 - η_t λ)``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
import re
import struct
import time
from typing import Any
import urllib.error

import numpy as np
import torch

from . import remote as _remote
from .remote import (
    GGML_TYPE_NAMES,
    LocalSafetensorsStore,
    RemoteSafetensorsIndex,
    _resolve_key,
    awq_quant_params,
    decode_safetensors_tensor,
    fetch_gguf_float_slice_raw,
    fetch_gguf_tensor_remote,
    get_hf_tensor_meta,
    get_hf_tensor_shape,
    open_hf_safetensors,
    open_local_safetensors,
    parse_gguf_local,
    parse_gguf_remote,
    pick_default_gguf_file,
    read_gguf_tensor_local,
    stream_hf_embed_rows,
    stream_hf_tensor_slice_raw,
    stream_hf_tensors,
)


_PAIRED_NORM_MODES = frozenset({
    "input+post_attention_layernorm",
    "gguf_attn+ffn_norm",
    "ln_1+ln_2",
})
_SINGLE_NORM_MODES = frozenset({
    "input_layernorm",
    "gguf_attn_norm",
    "backbone_layer_norm",
})


# ---------------------------------------------------------------------------
# Unified local / remote source adapter
# ---------------------------------------------------------------------------

def _is_local_path(target: str) -> bool:
    return Path(target).exists()


def _is_gguf_file_path(path: Path) -> bool:
    if not path.is_file():
        return False
    if path.suffix.lower() == ".gguf":
        return True
    try:
        with path.open("rb") as f:
            return f.read(4) == b"GGUF"
    except OSError:
        return False


class _ArchSource:
    """Thin uniform accessor for local/remote safetensors and GGUF checkpoints."""

    def __init__(
        self,
        target: str,
        *,
        revision: str = "main",
        prefix: str = "",
        gguf_file: str | None = None,
    ) -> None:
        self.target = target
        self.revision = revision
        self.prefix = prefix
        self.gguf_file = gguf_file
        self.kind: str = "hf_safetensors"
        self.remote_idx: RemoteSafetensorsIndex | None = None
        self.local_store: LocalSafetensorsStore | None = None
        self.gguf_parsed: dict[str, Any] | None = None
        self.local_gguf_path: Path | None = None

        if _is_local_path(target):
            p = Path(target)
            if _is_gguf_file_path(p):
                self.kind = "local_gguf"
                self.local_gguf_path = p
                self.gguf_parsed = parse_gguf_local(p)
            else:
                self.kind = "local_safetensors"
                self.local_store = open_local_safetensors(p)
        else:
            if gguf_file is not None or target.lower().endswith("-gguf"):
                fname = gguf_file
                if fname is None:
                    try:
                        fname = pick_default_gguf_file(target, revision=revision)
                    except Exception:
                        fname = None
                if fname is not None:
                    self.kind = "hf_gguf"
                    self.gguf_file = fname
                    self.gguf_parsed = parse_gguf_remote(target, fname, revision=revision)
                    return
            try:
                self.remote_idx = open_hf_safetensors(target, revision=revision, prefix=prefix)
                self.kind = "hf_safetensors"
            except urllib.error.HTTPError as st_err:
                # Only fall back to remote GGUF when safetensors files are genuinely absent (404).
                # Never swallow commit-conflict, auth, truncation, or integrity errors!
                if st_err.code != 404:
                    raise
                try:
                    fname = gguf_file or pick_default_gguf_file(target, revision=revision)
                    self.kind = "hf_gguf"
                    self.gguf_file = fname
                    self.gguf_parsed = parse_gguf_remote(target, fname, revision=revision)
                except Exception:
                    raise st_err
            except FileNotFoundError as st_err:
                try:
                    fname = gguf_file or pick_default_gguf_file(target, revision=revision)
                    self.kind = "hf_gguf"
                    self.gguf_file = fname
                    self.gguf_parsed = parse_gguf_remote(target, fname, revision=revision)
                except Exception:
                    raise st_err

    @property
    def resolved_commit(self) -> str | None:
        if self.remote_idx is not None:
            return self.remote_idx.resolved_commit
        if self.gguf_parsed is not None:
            return self.gguf_parsed.get("resolved_commit")
        return None

    @property
    def config(self) -> dict[str, Any]:
        if self.remote_idx is not None:
            return self.remote_idx.config
        if self.local_store is not None:
            return self.local_store.config
        return {}

    @property
    def tensor_names(self) -> list[str]:
        if self.remote_idx is not None:
            return self.remote_idx.tensor_names
        if self.local_store is not None:
            return self.local_store.tensor_names
        if self.gguf_parsed is not None:
            return list(self.gguf_parsed["tensors"].keys())
        return []

    @property
    def is_awq(self) -> bool:
        if self.remote_idx is not None:
            return self.remote_idx.is_awq_quantized
        if self.local_store is not None:
            return self.local_store.is_awq_quantized
        return False

    @property
    def is_mlx(self) -> bool:
        if self.remote_idx is not None:
            return self.remote_idx.is_mlx_quantized
        if self.local_store is not None:
            return self.local_store.is_mlx_quantized
        return False

    def is_tensor_mlx(self, key: str) -> bool:
        if self.remote_idx is not None:
            act = self.resolve_key(key)
            return act is not None and self.remote_idx.is_tensor_mlx_quantized(act)
        if self.local_store is not None:
            act = self.resolve_key(key)
            return act is not None and self.local_store.is_tensor_mlx_quantized(act)
        return False

    def resolve_awq_triplet(self, key: str) -> tuple[str, str, str] | None:
        if self.remote_idx is not None:
            return self.remote_idx.resolve_awq_triplet(key)
        if self.local_store is not None:
            return self.local_store.resolve_awq_triplet(key)
        return None

    def is_tensor_awq(self, key: str) -> bool:
        if self.remote_idx is not None:
            if key.endswith(".qweight"):
                if not self.remote_idx.is_awq_quantized:
                    return False
                meta = self.get_tensor_meta(key)
                return meta is not None and meta[0] in _AWQ_PACKED_INT_DTYPES
            return self.remote_idx.is_tensor_awq_quantized(key)
        if self.local_store is not None:
            if key.endswith(".qweight"):
                if not self.local_store.is_awq_quantized:
                    return False
                meta = self.get_tensor_meta(key)
                return meta is not None and meta[0] in _AWQ_PACKED_INT_DTYPES
            return self.local_store.is_tensor_awq_quantized(key)
        return False

    def resolve_key(self, key: str) -> str | None:
        if self.remote_idx is not None:
            return _resolve_key(self.remote_idx, key)
        if self.local_store is not None:
            return _remote._resolve_key_in_map(self.local_store.weight_map, key)
        if self.gguf_parsed is not None:
            return key if key in self.gguf_parsed["tensors"] else None
        return None

    def get_tensor_meta(self, key: str) -> tuple[str, list[int]] | None:
        if self.remote_idx is not None:
            return get_hf_tensor_meta(self.remote_idx, key)
        if self.local_store is not None:
            actual = self.resolve_key(key)
            return self.local_store.get_tensor_meta(actual or key)
        if self.gguf_parsed is not None and key in self.gguf_parsed["tensors"]:
            dims, ttype, _ = self.gguf_parsed["tensors"][key]
            return GGML_TYPE_NAMES.get(ttype, f"GGML_{ttype}"), [int(d) for d in reversed(dims)]
        return None

    def get_shape(self, key: str) -> list[int] | None:
        if self.remote_idx is not None:
            return get_hf_tensor_shape(self.remote_idx, key)
        if self.local_store is not None:
            # Resolve packed AWQ triplets BEFORE floating-key aliases so decoys cannot shadow packed shapes!
            if self.local_store.is_awq_quantized and key.endswith(".weight") and self.local_store.resolve_awq_triplet(key) is not None:
                return self.local_store.get_tensor_shape(key)
            actual = self.resolve_key(key)
            return self.local_store.get_tensor_shape(actual or key)
        if self.gguf_parsed is not None and key in self.gguf_parsed["tensors"]:
            dims = self.gguf_parsed["tensors"][key][0]
            return [int(d) for d in reversed(dims)]
        return None

    def load_tensors(
        self,
        keys: list[str],
        *,
        preserve_f64: bool = False,
    ) -> tuple[dict[str, torch.Tensor], float]:
        if self.remote_idx is not None:
            tensors, mb, _ = stream_hf_tensors(self.target, keys, index=self.remote_idx, preserve_f64=preserve_f64)
            return tensors, mb
        if self.local_store is not None:
            resolved_pairs: list[tuple[str, str]] = []
            for req in keys:
                # Resolve packed AWQ triplets BEFORE floating-key aliases so wrapped decoys cannot shadow packed weights!
                if self.local_store.is_awq_quantized and req.endswith(".weight") and self.local_store.resolve_awq_triplet(req) is not None:
                    resolved_pairs.append((req, req))
                else:
                    act = self.resolve_key(req)
                    resolved_pairs.append((req, act if act is not None else req))
            load_keys = list(dict.fromkeys(act for _, act in resolved_pairs))
            loaded = self.local_store.load_tensors(load_keys, unpack_mlx=True, unpack_awq=True)
            out = {req: loaded[act] for req, act in resolved_pairs if act in loaded}
            mb = sum(t.numel() * t.element_size() for t in out.values()) / (1024 * 1024)
            return out, mb
        if self.gguf_parsed is not None:
            out_g: dict[str, torch.Tensor] = {}
            total_mb = 0.0
            for k in keys:
                if k not in self.gguf_parsed["tensors"]:
                    continue
                if self.kind == "hf_gguf":
                    ten, mb = fetch_gguf_tensor_remote(self.gguf_parsed, k)
                else:
                    ten, mb = read_gguf_tensor_local(self.gguf_parsed, k)
                out_g[k] = ten
                total_mb += mb
            return out_g, total_mb
        return {}, 0.0

    def load_slice_raw(
        self,
        key: str,
        max_rows: int = 256,
        row_offset: int = 0,
    ) -> tuple[bytes, str, list[int], float]:
        if self.remote_idx is not None:
            return stream_hf_tensor_slice_raw(
                self.target,
                key,
                max_rows=max_rows,
                index=self.remote_idx,
                row_offset=row_offset,
            )
        if self.local_store is not None:
            act = self.resolve_key(key)
            if act is None:
                raise KeyError(f"Tensor {key!r} not found in {self.target}")
            raw, dt, shape = self.local_store.read_tensor_slice_raw(act, max_rows=max_rows, row_offset=row_offset)
            return raw, dt, shape, len(raw) / (1024 * 1024)
        raise RuntimeError(f"Raw safetensors slice read not supported for {self.kind}")

    def load_embed_rows(
        self,
        key: str,
        n_rows: int,
        row_offset: int = 0,
        *,
        preserve_f64: bool = False,
    ) -> tuple[torch.Tensor, float]:
        if self.remote_idx is not None:
            return stream_hf_embed_rows(
                self.target,
                n_rows,
                key=key,
                index=self.remote_idx,
                row_offset=row_offset,
                preserve_f64=preserve_f64,
            )
        if self.local_store is not None:
            act = self.resolve_key(key)
            if act is None:
                raise KeyError(f"Tensor {key!r} not found in {self.target}")
            rows = self.local_store.read_tensor_rows(act, n_rows, row_offset=row_offset, preserve_f64=preserve_f64)
            return rows, rows.numel() * rows.element_size() / (1024 * 1024)
        raise RuntimeError(f"Embedding row slicing not supported for {self.kind}")


def _safe_float(x: float | None, ndigits: int = 4) -> float | None:
    if x is None:
        return None
    v = float(x)
    if not math.isfinite(v):
        return None
    return round(v, ndigits)


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or len(b) < 2:
        return None
    ac = a.astype(np.float64) - float(np.mean(a))
    bc = b.astype(np.float64) - float(np.mean(b))
    den = float(np.linalg.norm(ac) * np.linalg.norm(bc))
    if not math.isfinite(den) or den <= 1e-18:
        return None
    val = float(np.dot(ac, bc) / den)
    return val if math.isfinite(val) else None


# ---------------------------------------------------------------------------
# 1. LAYER-ASSEMBLY TOMOGRAPHY (anatomy_hf)
# ---------------------------------------------------------------------------

@dataclass
class InteriorSeam:
    layer: int
    adj_centered_cos: float
    adj_vec_cos: float
    drop_z: float


@dataclass
class ClonedBand:
    start_a: int
    end_a: int
    start_b: int
    end_b: int
    offset: int
    length: int
    mean_centered_cos: float
    mean_vec_cos: float


@dataclass
class ParentRecipeSegment:
    target_start: int
    target_end: int
    parent_start: int
    parent_end: int
    length: int
    mean_cos: float


@dataclass
class AnatomyReport:
    target: str
    parent: str | None
    verdict: str
    n_layers: int
    hidden_dim: int
    norm_keys_mode: str
    median_adj_centered_cos: float | None
    min_interior_adj_centered_cos: float | None
    min_interior_seam_layer: int | None
    sharp_interior_seams: list[InteriorSeam] = field(default_factory=list)
    cloned_bands: list[ClonedBand] = field(default_factory=list)
    n_nonlocal_clone_pairs: int = 0
    parent_n_layers: int | None = None
    parent_mean_best_cos: float | None = None
    recovered_recipe: str | None = None
    parent_segments: list[ParentRecipeSegment] = field(default_factory=list)
    predicted_parent_layers: list[int] = field(default_factory=list)
    is_parent_recipe_spliced: bool | None = None
    issue_tags: list[str] = field(default_factory=list)
    target_commit: str | None = None
    parent_commit: str | None = None
    coverage: dict[str, Any] = field(default_factory=dict)
    elapsed_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_LM_NORM_PREFIX_RE = r"(?:(?:model\.language_model|language_model\.model|language_model|model)\.)?"


def _assign_unique_layer_key(
    mapping: dict[int, str],
    layer: int,
    key: str,
    role: str,
    target_desc: str = "",
) -> None:
    """Assign ``mapping[layer] = key``, rejecting ambiguous duplicate aliases deterministically."""
    prev = mapping.get(layer)
    if prev is not None and prev != key:
        where = f" in {target_desc}" if target_desc else ""
        raise ValueError(
            f"Ambiguous duplicate {role} aliases for layer {layer}{where}: {sorted([prev, key])}"
        )
    mapping[layer] = key


def _discover_layer_norm_keys(
    tensor_names: list[str],
    target_desc: str = "",
) -> tuple[list[int], dict[int, list[str]], str, list[str]]:
    """Discover per-layer RMSNorm / LayerNorm keys across Transformer & hybrid architectures.

    Returns ``(layers, key_map, norm_mode, extra_unpaired_keys_for_finiteness)``.
    When a post-attention/FFN norm is missing on a subset of layers, falls back to the primary
    input norm across ALL layers rather than silently dropping layers!
    Rejects ambiguous duplicate norm aliases for the same layer deterministically (order-independent).
    """
    text_names = [
        k for k in tensor_names
        if not any(tok in k.lower() for tok in ("vision_tower", "vision_model", "visual.", "audio_tower", "audio_model"))
    ]

    # Pattern 1: HF standard / multimodal input_layernorm + post_attention_layernorm (all recognized LM aliases)
    pat_in = re.compile(rf"^{_LM_NORM_PREFIX_RE}layers\.(\d+)\.input_layernorm\.weight$")
    pat_post = re.compile(rf"^{_LM_NORM_PREFIX_RE}layers\.(\d+)\.post_attention_layernorm\.weight$")
    in_m: dict[int, str] = {}
    post_m: dict[int, str] = {}
    for k in text_names:
        m = pat_in.match(k)
        if m:
            _assign_unique_layer_key(in_m, int(m.group(1)), k, "input_layernorm", target_desc)
        m2 = pat_post.match(k)
        if m2:
            _assign_unique_layer_key(post_m, int(m2.group(1)), k, "post_attention_layernorm", target_desc)
    if in_m:
        ls = sorted(in_m)
        if set(ls) <= set(post_m):
            orphans = [post_m[l] for l in sorted(set(post_m) - set(ls))]
            return ls, {l: [in_m[l], post_m[l]] for l in ls}, "input+post_attention_layernorm", orphans
        return ls, {l: [in_m[l]] for l in ls}, "input_layernorm", [post_m[l] for l in sorted(post_m)]

    # Pattern 2: GGUF blk.{i}.attn_norm.weight + ffn_norm.weight
    pat_ga = re.compile(r"^blk\.(\d+)\.attn_norm\.weight$")
    pat_gf = re.compile(r"^blk\.(\d+)\.ffn_norm\.weight$")
    ga: dict[int, str] = {}
    gf: dict[int, str] = {}
    for k in text_names:
        m = pat_ga.match(k)
        if m:
            _assign_unique_layer_key(ga, int(m.group(1)), k, "attn_norm", target_desc)
        m2 = pat_gf.match(k)
        if m2:
            _assign_unique_layer_key(gf, int(m2.group(1)), k, "ffn_norm", target_desc)
    if ga:
        ls = sorted(ga)
        if set(ls) <= set(gf):
            orphans = [gf[l] for l in sorted(set(gf) - set(ls))]
            return ls, {l: [ga[l], gf[l]] for l in ls}, "gguf_attn+ffn_norm", orphans
        return ls, {l: [ga[l]] for l in ls}, "gguf_attn_norm", [gf[l] for l in sorted(gf)]

    # Pattern 3: GPT-2 / GPT-NeoX ln_1 + ln_2
    pat_ln1 = re.compile(r"^(?:transformer\.h|gpt_neox\.layers|model\.layers)\.(\d+)\.(?:ln_1|input_layernorm)\.weight$")
    pat_ln2 = re.compile(r"^(?:transformer\.h|gpt_neox\.layers|model\.layers)\.(\d+)\.(?:ln_2|post_attention_layernorm)\.weight$")
    l1: dict[int, str] = {}
    l2: dict[int, str] = {}
    for k in text_names:
        m = pat_ln1.match(k)
        if m:
            _assign_unique_layer_key(l1, int(m.group(1)), k, "ln_1", target_desc)
        m2 = pat_ln2.match(k)
        if m2:
            _assign_unique_layer_key(l2, int(m2.group(1)), k, "ln_2", target_desc)
    if l1:
        ls = sorted(l1)
        if set(ls) <= set(l2):
            orphans = [l2[l] for l in sorted(set(l2) - set(ls))]
            return ls, {l: [l1[l], l2[l]] for l in ls}, "ln_1+ln_2", orphans
        return ls, {l: [l1[l]] for l in ls}, "input_layernorm", [l2[l] for l in sorted(l2)]

    # Pattern 4: Hybrid Mamba / Nemotron-H backbone.layers.{i}.norm.weight
    pat_bb = re.compile(r"^(?:backbone|model)\.layers\.(\d+)\.norm\.weight$")
    bb: dict[int, str] = {}
    for k in text_names:
        m = pat_bb.match(k)
        if m:
            _assign_unique_layer_key(bb, int(m.group(1)), k, "backbone_norm", target_desc)
    if bb:
        ls = sorted(bb)
        return ls, {l: [bb[l]] for l in ls}, "backbone_layer_norm", []

    return [], {}, "none", []


def _compress_parent_recipe(
    target_layers: list[int],
    pred_parent_layers: list[int],
    best_cos: list[float],
) -> tuple[list[ParentRecipeSegment], str]:
    if not target_layers:
        return [], ""
    segs: list[ParentRecipeSegment] = []
    start_idx = 0
    for i in range(1, len(target_layers) + 1):
        cont = (
            i < len(target_layers)
            and target_layers[i] == target_layers[i - 1] + 1
            and pred_parent_layers[i] == pred_parent_layers[i - 1] + 1
        )
        if not cont:
            seg_cos = float(np.mean(best_cos[start_idx:i]))
            segs.append(
                ParentRecipeSegment(
                    target_start=target_layers[start_idx],
                    target_end=target_layers[i - 1],
                    parent_start=pred_parent_layers[start_idx],
                    parent_end=pred_parent_layers[i - 1],
                    length=i - start_idx,
                    mean_cos=round(seg_cos, 4),
                )
            )
            start_idx = i
    recipe_str = " + ".join(
        f"parent[{s.parent_start}..{s.parent_end}]" if s.length > 1 else f"parent[{s.parent_start}]"
        for s in segs
    )
    return segs, recipe_str


_STRUCT_LEAF_SUFFIXES: tuple[str, ...] = (
    ".weight_scale_inv",
    ".weight_packed",
    ".weight_shape",
    ".weight_scale",
    ".input_scale",
    ".k_scale",
    ".v_scale",
    ".qweight",
    ".qzeros",
    ".scales",
    ".biases",
    ".g_idx",
    ".weight",
    ".bias",
)

_STRUCT_NORM_MODULES: frozenset[str] = frozenset(
    {
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
        "attn_norm",
        "ffn_norm",
        "ln_1",
        "ln_2",
        "norm",
    }
)

_STRUCT_LAYER_PAT = re.compile(
    r"^(?:(?:model\.language_model|language_model\.model|language_model|model|backbone|transformer|gpt_neox)\.)?"
    r"(?:layers|blk|h)\.(\d+)\.(.+)$"
)
_EXPERT_IDX_PAT = re.compile(r"\bexperts\.\d+\b")

# Recognized architectural submodule prefixes & leaves (prevents dummy tensor-name spoofing like aux_a/aux_b)
_RECOGNIZED_ARCH_BLOCKS: frozenset[str] = frozenset(
    {
        "self_attn",
        "attention",
        "attn",
        "linear_attn",
        "mamba",
        "mixer",
        "ssm",
        "conv",
        "short_conv",
        "recurrent",
        "gated_deltanet",
        "mlp",
        "feed_forward",
        "block_sparse_moe",
        "moe",
        "ffn",
        "shared_mlp",
    }
)

_RECOGNIZED_ARCH_LEAVES: frozenset[str] = frozenset(
    {
        # Standard & MLA attention
        "q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "out_proj",
        "wq", "wk", "wv", "wo", "wq_a", "wq_b", "wkv_a", "wkv_b",
        "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj",
        "q_norm", "k_norm", "q_a_layernorm", "kv_a_layernorm",
        "c_attn", "c_proj", "query_key_value", "dense", "indexer",
        # Hybrid linear / KDA / Mamba / SSM / DeltaNet / Conv leaves
        "q_conv1d", "k_conv1d", "v_conv1d", "conv1d", "short_conv",
        "a_log", "dt_bias", "d", "a_proj", "b_proj", "f_a_proj", "f_b_proj",
        "g_a_proj", "g_b_proj", "o_norm", "beta_proj", "in_proj", "x_proj",
        "dt_proj", "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a",
        "norm", "dt_proj_bias",
        # Dense MLP & MoE
        "gate_proj", "up_proj", "down_proj", "gate_up_proj",
        "w1", "w2", "w3", "c_fc", "fc1", "fc2", "dense_h_to_4h", "dense_4h_to_h",
        "gate", "router", "e_score_correction_bias", "shared_expert_gate",
        # GGUF canonical layer leaves
        "attn_q", "attn_k", "attn_v", "attn_output", "attn_qkv",
        "ffn_gate", "ffn_up", "ffn_down", "ffn_gate_inp",
        "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps",
        "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
        "ssm_in", "ssm_out", "ssm_conv1d", "ssm_x", "ssm_dt", "ssm_a", "ssm_d",
    }
)

_NON_HYBRID_MODEL_TYPES: frozenset[str] = frozenset(
    {
        "llama", "mistral", "qwen2", "qwen3", "qwen2_moe", "qwen3_moe",
        "gemma", "gemma2", "gemma3", "gemma3_text", "phi", "phi3",
        "olmo", "olmo2", "mixtral", "deepseek_v2", "deepseek_v3",
        "gpt2", "gpt_neox", "falcon", "internlm2", "yi", "starcoder2",
    }
)

_HYBRID_CONFIG_HINT_KEYS: frozenset[str] = frozenset(
    {
        "layer_types",
        "hybrid_override_pattern",
        "attn_layer_offset",
        "attn_layer_period",
        "full_attention_interval",
        "linear_conv_kernel_dim",
        "ssm_cfg",
        "mamba_d_state",
        "mamba_d_conv",
        "kda_layers",
        "dsa_layers",
        "is_hybrid",
    }
)


def _is_recognized_arch_module(mod: str) -> bool:
    """Return True only for recognized transformer/SSM/MoE architectural modules (blocks dummy key spoofing)."""
    parts = mod.split(".")
    leaf = parts[-1].lower()
    if len(parts) == 1:
        return leaf in _RECOGNIZED_ARCH_LEAVES
    if parts[0].lower() not in _RECOGNIZED_ARCH_BLOCKS:
        return False
    return leaf in _RECOGNIZED_ARCH_LEAVES


def _config_disallows_hybrid(config: dict[str, Any] | None) -> bool:
    """Return True when config.json explicitly declares a homogeneous non-hybrid architecture with no hybrid schedule."""
    if not isinstance(config, dict) or not config:
        return False
    containers = [config]
    if isinstance(config.get("text_config"), dict):
        containers.append(config["text_config"])
    for c in containers:
        for hk in _HYBRID_CONFIG_HINT_KEYS:
            val = c.get(hk)
            if val is None or val is False or val == [] or val == {}:
                continue
            # A uniform layer_types list (e.g. ["full_attention"] * 32) is NOT a hybrid schedule!
            if hk == "layer_types" and isinstance(val, list):
                distinct_lt = {str(x).strip().lower() for x in val if x is not None and str(x).strip()}
                if len(distinct_lt) <= 1:
                    continue
            return False
    mtypes = [str(c.get("model_type", "")).strip().lower() for c in containers if c.get("model_type")]
    return bool(mtypes) and all(mt in _NON_HYBRID_MODEL_TYPES for mt in mtypes)


def _infer_structural_layer_types(
    tensor_names: list[str],
    sampled_layers: list[int],
    config: dict[str, Any] | None = None,
    tensor_shapes: dict[str, list[int]] | None = None,
) -> tuple[dict[int, str], dict[str, frozenset[str]]]:
    """Build deterministic per-layer module-set signatures from recognized architectural tensor names (0 extra bytes).

    Returns ``(layer_idx -> type_id, type_id -> frozenset_of_modules)``.
    Used to distinguish genuine hybrid architectures (e.g., KDA+DSA, Mamba+Attention, dense-prefix+MoE)
    from homogeneous Frankenmerges without weakening splice detection.
    """
    layer_set = set(sampled_layers)
    per_layer: dict[int, set[str]] = {l: set() for l in sampled_layers}
    for name in tensor_names:
        low = name.lower()
        if any(tok in low for tok in ("vision_tower", "vision_model", "visual.", "audio_tower", "audio_model", "mtp.")):
            continue
        m = _STRUCT_LAYER_PAT.match(name)
        if not m:
            continue
        l_idx = int(m.group(1))
        if l_idx not in layer_set:
            continue
        if tensor_shapes is not None:
            sh = tensor_shapes.get(name)
            if sh is not None and (not sh or max(sh) <= 1):
                continue
        mod = m.group(2)
        for sfx in _STRUCT_LEAF_SUFFIXES:
            if mod.endswith(sfx):
                mod = mod[: -len(sfx)]
                break
        if not mod or mod in _STRUCT_NORM_MODULES:
            continue
        mod = _EXPERT_IDX_PAT.sub("experts.*", mod)
        if not _is_recognized_arch_module(mod):
            continue
        per_layer[l_idx].add(mod)

    sig_to_id: dict[tuple[str, ...], str] = {}
    id_to_mods: dict[str, frozenset[str]] = {}
    out: dict[int, str] = {}
    for l in sampled_layers:
        mods = per_layer.get(l)
        if not mods:
            out[l] = ""
            continue
        sig = tuple(sorted(mods))
        tid = sig_to_id.get(sig)
        if tid is None:
            tid = f"T{len(sig_to_id)}"
            sig_to_id[sig] = tid
            id_to_mods[tid] = frozenset(sig)
        out[l] = tid
    # Cross-check config.json: if config explicitly declares a non-hybrid architecture with no hybrid schedule,
    # collapse alternating structural signatures unless genuine MoE vs dense prefix differences exist.
    if _config_disallows_hybrid(config) and len(id_to_mods) > 1:
        # Preserve only dense-vs-MoE distinction (e.g. DeepSeek L0..L2 dense prefix) and ignore fake alternation
        has_moe = any(any("experts." in mod for mod in ms) for ms in id_to_mods.values())
        if not has_moe:
            return {l: "T0" for l in sampled_layers if out.get(l)}, {"T0": frozenset()}
    return out, id_to_mods


def _types_mutually_distinct(
    t_a: str,
    t_b: str,
    type_module_sets: dict[str, frozenset[str]] | None,
) -> bool:
    """Return True when two layer types each possess modules absent from the other (not a key-drop subset)."""
    if not t_a or not t_b or t_a == t_b:
        return False
    if not type_module_sets:
        return True
    ma = type_module_sets.get(t_a)
    mb = type_module_sets.get(t_b)
    if not ma or not mb:
        return False
    return bool(ma - mb) and bool(mb - ma)


def _evaluate_structural_hybrid(
    layer_indices: list[int],
    layer_types: dict[int, str] | None,
    type_module_sets: dict[str, frozenset[str]] | None,
) -> tuple[dict[str, int], int, bool]:
    """Return ``(type_counts, distinct_transitions, is_structural_hybrid)``.

    Requires mutually non-subset architectural differences (so dropping keys from arbitrary layers
    cannot spoof a hybrid), a substantive minority layer fraction, and interleaved transitions.
    """
    L = len(layer_indices)
    type_counts: dict[str, int] = {}
    if not layer_types or L < 6:
        return type_counts, 0, False
    for l in layer_indices:
        lt = layer_types.get(int(l), "")
        if lt:
            type_counts[lt] = type_counts.get(lt, 0) + 1
    distinct_transitions = 0
    distinct_types_involved: set[str] = set()
    for i in range(1, L):
        if int(layer_indices[i]) - int(layer_indices[i - 1]) != 1:
            continue
        tp = layer_types.get(int(layer_indices[i - 1]), "")
        tc = layer_types.get(int(layer_indices[i]), "")
        if _types_mutually_distinct(tp, tc, type_module_sets):
            distinct_transitions += 1
            distinct_types_involved.add(tp)
            distinct_types_involved.add(tc)
    min_minority = max(3, int(math.ceil(0.10 * L))) if L >= 16 else max(2, int(math.ceil(0.15 * L)))
    min_transitions = max(4, int(math.ceil(0.15 * L))) if L >= 16 else 3
    qualifying = [t for t in distinct_types_involved if type_counts.get(t, 0) >= min_minority]
    # Verify at least one pair among qualifying types is mutually distinct
    has_distinct_pair = any(
        _types_mutually_distinct(qualifying[i], qualifying[j], type_module_sets)
        for i in range(len(qualifying))
        for j in range(i + 1, len(qualifying))
    )
    is_hybrid = bool(has_distinct_pair and distinct_transitions >= min_transitions)
    return type_counts, distinct_transitions, is_hybrid


def _normalize_anatomy_matrix(M: torch.Tensor, norm_keys_mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(M_c_base, M_v_unit)`` removing paired step-function and pure scalar-gain artifacts.

    When ``M`` concatenates two distinct norm vectors (e.g. ``[input_layernorm, post_attention_layernorm]``),
    normalizing each subvector independently eliminates:
      1. Pure scalar gain bumps (e.g. Qwen2.5-7B L9 ``post_attention_layernorm`` jumping 0.70 -> 1.04 -> 0.65
         at 0.993 cosine) that would otherwise flip signs across the cross-layer mean and mimic a splice seam.
      2. Paired step-function ratios (e.g. GLM-5.3 flat norms ``in ≈ 0.06 | post ≈ 0.45``) that would otherwise
         inflate within-layer cosine ``S_v`` to 0.999+ across unrelated layers and fabricate cloned bands.
    """
    is_paired = (
        norm_keys_mode in _PAIRED_NORM_MODES
        and M.ndim == 2
        and int(M.shape[1]) >= 2
        and int(M.shape[1]) % 2 == 0
    )
    if is_paired:
        half = int(M.shape[1]) // 2
        a, b = M[:, :half], M[:, half:]
        a_u = a / a.norm(dim=1, keepdim=True).clamp(min=1e-12)
        b_u = b / b.norm(dim=1, keepdim=True).clamp(min=1e-12)
        M_c_base = torch.cat([a_u, b_u], dim=1)
        a_v = a - a.mean(dim=1, keepdim=True)
        b_v = b - b.mean(dim=1, keepdim=True)
        a_vn = a_v / a_v.norm(dim=1, keepdim=True).clamp(min=1e-12)
        b_vn = b_v / b_v.norm(dim=1, keepdim=True).clamp(min=1e-12)
        mv_cat = torch.cat([a_vn, b_vn], dim=1)
        M_v_unit = mv_cat / mv_cat.norm(dim=1, keepdim=True).clamp(min=1e-12)
        return M_c_base, M_v_unit

    Mv = M - M.mean(dim=1, keepdim=True)
    M_v_unit = Mv / Mv.norm(dim=1, keepdim=True).clamp(min=1e-12)
    return M, M_v_unit


def analyze_layer_anatomy(
    layer_indices: list[int],
    layer_vectors: torch.Tensor,
    *,
    target_name: str = "target",
    norm_keys_mode: str = "custom",
    parent_indices: list[int] | None = None,
    parent_vectors: torch.Tensor | None = None,
    parent_name: str | None = None,
    layer_types: dict[int, str] | None = None,
    type_module_sets: dict[str, frozenset[str]] | None = None,
) -> AnatomyReport:
    """Pure-tensor layer-assembly tomography on per-layer norm vectors ``[L, D]``."""
    M = layer_vectors.detach().cpu().double()
    L = int(M.shape[0]) if M.ndim >= 1 else 0
    D = int(M.shape[1]) if M.ndim == 2 else 0
    issues: list[str] = []

    # 1. Integrity checks FIRST — never mask NaN/Inf or shape mismatch behind early returns!
    if M.numel() > 0 and not bool(torch.isfinite(M).all().item()):
        issues.append("NON_FINITE_WEIGHTS")
    if parent_vectors is not None:
        P_check = parent_vectors.detach().cpu().double()
        if P_check.numel() > 0 and not bool(torch.isfinite(P_check).all().item()):
            if "NON_FINITE_WEIGHTS" not in issues:
                issues.append("NON_FINITE_WEIGHTS")
        elif M.ndim == 2 and P_check.ndim == 2 and L > 0 and int(P_check.shape[0]) > 0 and int(P_check.shape[1]) != D:
            issues.append(f"SHAPE_MISMATCH(layer_norms({list(M.shape)} vs {list(P_check.shape)}))")

    if "NON_FINITE_WEIGHTS" in issues:
        return AnatomyReport(
            target=target_name,
            parent=parent_name,
            verdict="NON_FINITE_WEIGHTS",
            n_layers=L,
            hidden_dim=D,
            norm_keys_mode=norm_keys_mode,
            median_adj_centered_cos=None,
            min_interior_adj_centered_cos=None,
            min_interior_seam_layer=None,
            parent_n_layers=int(parent_vectors.shape[0]) if parent_vectors is not None else None,
            issue_tags=issues,
        )
    if any(t.startswith("SHAPE_MISMATCH") for t in issues):
        return AnatomyReport(
            target=target_name,
            parent=parent_name,
            verdict="SHAPE_MISMATCH",
            n_layers=L,
            hidden_dim=D,
            norm_keys_mode=norm_keys_mode,
            median_adj_centered_cos=None,
            min_interior_adj_centered_cos=None,
            min_interior_seam_layer=None,
            parent_n_layers=int(parent_vectors.shape[0]) if parent_vectors is not None else None,
            issue_tags=issues,
        )

    if L < 6 or D <= 0:
        return AnatomyReport(
            target=target_name,
            parent=parent_name,
            verdict="INSUFFICIENT_LAYERS",
            n_layers=L,
            hidden_dim=D,
            norm_keys_mode=norm_keys_mode,
            median_adj_centered_cos=None,
            min_interior_adj_centered_cos=None,
            min_interior_seam_layer=None,
            parent_n_layers=int(parent_vectors.shape[0]) if parent_vectors is not None else None,
            issue_tags=issues,
        )

    # 2. Cross-layer centered cosine on scale-normalized norm subvectors
    # (eliminates paired [small | BIG] step-function clones and pure scalar-gain bumps while
    # preserving directional splice seams and per-channel clone fingerprints)
    M_c_base, Mn_v = _normalize_anatomy_matrix(M, norm_keys_mode)
    mu_cross = M_c_base.mean(dim=0, keepdim=True)
    Mc = M_c_base - mu_cross
    Mc_norm = Mc.norm(dim=1, keepdim=True)
    constant_norms = float(Mc_norm.max().item()) <= 1e-12

    seams: list[InteriorSeam] = []
    bands: list[ClonedBand] = []
    clone_pairs = 0
    min_int_val: float | None = None
    min_int_layer: int | None = None
    med_adj: float | None = None
    heterogeneous = False
    is_periodic_hybrid = False
    is_structural_hybrid = False

    is_consec = [int(layer_indices[i]) - int(layer_indices[i - 1]) == 1 for i in range(1, L)]
    consec_adj = [ai for ai, ok in enumerate(is_consec) if ok]
    int_lo = 2 if L >= 10 else 1
    int_hi = L - 2 if L >= 10 else L - 1
    interior_adj_indices = [ai for ai in range(int_lo - 1, max(int_lo, int_hi - 1)) if is_consec[ai]]

    type_counts, n_type_transitions, is_structural_hybrid = _evaluate_structural_hybrid(
        layer_indices, layer_types, type_module_sets
    )

    layer_min_all = int(layer_indices[0])

    def _is_structural_boundary(ai: int) -> bool:
        if not layer_types:
            return False
        l_prev = int(layer_indices[ai])
        l_curr = int(layer_indices[ai + 1])
        t_prev = layer_types.get(l_prev, "")
        t_curr = layer_types.get(l_curr, "")
        if not _types_mutually_distinct(t_prev, t_curr, type_module_sets):
            return False
        # Require multi-layer mutually distinct architectural types (or single dense prefix L0 -> multi-layer MoE)
        if type_counts.get(t_prev, 0) >= 2 and type_counts.get(t_curr, 0) >= 2:
            return True
        if l_prev == layer_min_all and type_counts.get(t_curr, 0) >= 2:
            return True
        return False

    same_type_interior = [ai for ai in interior_adj_indices if not _is_structural_boundary(ai)]
    same_type_consec = [ai for ai in consec_adj if not _is_structural_boundary(ai)]
    baseline_indices = same_type_interior or same_type_consec or interior_adj_indices or consec_adj

    if not constant_norms:
        Mn_c = Mc / Mc_norm.clamp(min=1e-12)
        S_c = (Mn_c @ Mn_c.T).numpy()

        S_v = (Mn_v @ Mn_v.T).numpy()
        raw_norms = M.norm(dim=1).numpy()

        # Map physical layer indices -> compressed row positions so ALL adjacency, period, and band
        # geometry uses true physical layer indices (never distorted by missing-layer gaps!).
        pos_by_layer: dict[int, int] = {int(l): idx for idx, l in enumerate(layer_indices)}
        layer_min = int(layer_indices[0])
        layer_max = int(layer_indices[-1])
        layer_span = layer_max - layer_min + 1

        adj_c = np.array([S_c[i - 1, i] for i in range(1, L)], dtype=np.float64)
        adj_v = np.array([S_v[i - 1, i] for i in range(1, L)], dtype=np.float64)

        # Never synthesize fake adjacency statistics from non-consecutive pairs when no adjacent layers exist!
        if baseline_indices:
            med_adj = float(np.median(adj_c[baseline_indices]))
            mad_adj = float(np.median(np.abs(adj_c[baseline_indices] - med_adj)))
            scale = max(1.4826 * mad_adj, 0.05)
            heterogeneous = med_adj < 0.70

            for ai in interior_adj_indices:
                if _is_structural_boundary(ai):
                    continue
                val_c = float(adj_c[ai])
                val_v = float(adj_v[ai])
                dz = (med_adj - val_c) / scale
                if min_int_val is None or val_c < min_int_val:
                    min_int_val = val_c
                    min_int_layer = int(layer_indices[ai + 1])
                is_seam = (
                    not heterogeneous
                    and not is_structural_hybrid
                    and dz >= 4.5
                    and (val_c < -0.15 or (val_c < 0.15 and (med_adj - val_c) >= 0.55))
                )
                if is_seam:
                    seams.append(
                        InteriorSeam(
                            layer=int(layer_indices[ai + 1]),
                            adj_centered_cos=round(val_c, 4),
                            adj_vec_cos=round(val_v, 4),
                            drop_z=round(dz, 2),
                        )
                    )
            seams.sort(key=lambda s: s.adj_centered_cos)
        else:
            med_adj = None
            heterogeneous = False

        # Detect periodic alternating hybrid architectures independently of med_adj < 0.70 (since AABB/AAAB/AAB
        # with a single omission can have med_adj >= 0.70!), requiring BOTH:
        #  - repeating sharp within-cycle layer-type transitions (>= 2 transitions < 0.50 and >= 15% of consecutive pairs,
        #    so smooth depth-upscaled models like SOLAR with 1-2 isolated seams never match), AND
        #  - physical 1-cycle (l -> l + p) AND 2-cycle (l -> l + 2*p) periodic returns >= 0.80 (>= 70% of 1-cycle pairs),
        #    so a single duplicated block like [B4, B4, unrelated4] can never dominate the median!
        consec_vals = adj_c[consec_adj] if consec_adj else np.array([], dtype=np.float64)
        n_low_adj = int((consec_vals < 0.50).sum()) if len(consec_vals) > 0 else 0
        has_repeating_transitions = (
            len(consec_vals) > 0
            and n_low_adj >= 2
            and (n_low_adj / float(len(consec_vals))) >= 0.15
        )
        if heterogeneous or has_repeating_transitions:
            for period in (2, 3, 4):
                if layer_span >= 3 * period:
                    p1_pairs = [
                        S_c[pos_by_layer[l], pos_by_layer[l + period]]
                        for l in layer_indices
                        if (l + period) in pos_by_layer
                    ]
                    p2_pairs = [
                        S_c[pos_by_layer[l], pos_by_layer[l + 2 * period]]
                        for l in layer_indices
                        if (l + 2 * period) in pos_by_layer
                    ]
                    if (
                        len(p1_pairs) >= period
                        and len(p2_pairs) >= max(2, period - 1)
                        and float(np.median(np.array(p1_pairs, dtype=np.float64))) >= 0.80
                        and float(np.mean(np.array(p1_pairs, dtype=np.float64) >= 0.80)) >= 0.70
                        and float(np.median(np.array(p2_pairs, dtype=np.float64))) >= 0.80
                    ):
                        is_periodic_hybrid = True
                        seams = []  # Periodic layer-type transitions are architectural, not Frankenstein seams
                        break

        if is_structural_hybrid:
            seams = []

        if not is_periodic_hybrid:
            min_off = 4 if layer_span >= 16 else 2
            min_run = 4 if layer_span >= 16 else 3

            def _is_clone(i: int, j: int) -> bool:
                if layer_types:
                    ti = layer_types.get(int(layer_indices[i]), "")
                    tj = layer_types.get(int(layer_indices[j]), "")
                    if _types_mutually_distinct(ti, tj, type_module_sets):
                        return False
                if S_c[i, j] < 0.96 or S_v[i, j] < 0.99:
                    return False
                nr = max(raw_norms[i], raw_norms[j], 1e-12)
                if abs(raw_norms[i] - raw_norms[j]) / nr > 0.20:
                    return False
                return True

            if is_structural_hybrid:
                # Even on a genuine non-periodic structural hybrid, detect exact cloned blocks within each
                # homogeneous layer type (e.g. a duplicated block of KDA+DSA layers at a shared offset)
                # using a strict clone threshold so natural gradual drift across same-type layers never false-alarms.
                def _is_hybrid_clone(i: int, j: int) -> bool:
                    if not _is_clone(i, j):
                        return False
                    if S_c[i, j] < 0.985 or S_v[i, j] < 0.995:
                        return False
                    nr = max(raw_norms[i], raw_norms[j], 1e-12)
                    return abs(raw_norms[i] - raw_norms[j]) / nr <= 0.10

                clone_fn = _is_hybrid_clone
            else:
                clone_fn = _is_clone

            candidate_offsets: set[int] = set()
            for i in range(L):
                li = int(layer_indices[i])
                for j in range(i + 1, L):
                    phys_d = int(layer_indices[j]) - li
                    if phys_d >= min_off and clone_fn(i, j):
                        clone_pairs += 1
                        candidate_offsets.add(phys_d)

            # Build contiguous cloned bands in physical layer-index space: any missing layer breaks a run,
            # and reported offsets are true physical layer offsets!
            for d in sorted(candidate_offsets):
                if d > layer_span - min_run:
                    continue
                run_start: int | None = None
                for l in range(layer_min, layer_max - d + 2):
                    ok = (
                        l <= layer_max - d
                        and l in pos_by_layer
                        and (l + d) in pos_by_layer
                        and clone_fn(pos_by_layer[l], pos_by_layer[l + d])
                    )
                    if ok and run_start is None:
                        run_start = l
                    elif not ok and run_start is not None:
                        run_len = l - run_start
                        if run_len >= min_run:
                            c_vals = [float(S_c[pos_by_layer[k], pos_by_layer[k + d]]) for k in range(run_start, l)]
                            v_vals = [float(S_v[pos_by_layer[k], pos_by_layer[k + d]]) for k in range(run_start, l)]
                            bands.append(
                                ClonedBand(
                                    start_a=int(run_start),
                                    end_a=int(l - 1),
                                    start_b=int(run_start + d),
                                    end_b=int(l - 1 + d),
                                    offset=int(d),
                                    length=int(run_len),
                                    mean_centered_cos=round(float(np.mean(c_vals)), 4),
                                    mean_vec_cos=round(float(np.mean(v_vals)), 4),
                                )
                            )
                        run_start = None
            bands.sort(key=lambda b: (-b.length, -b.mean_centered_cos))
    else:
        med_adj = 1.0 if baseline_indices else None
        min_int_val = 1.0 if interior_adj_indices else None

    # 3. Optional parent layer alignment
    p_n_layers: int | None = None
    p_mean_cos: float | None = None
    recipe_str: str | None = None
    p_segs: list[ParentRecipeSegment] = []
    pred_parents: list[int] = []
    is_spliced: bool | None = None

    if parent_vectors is not None and parent_indices is not None and len(parent_indices) > 0:
        P = parent_vectors.detach().cpu().double()
        p_n_layers = int(P.shape[0])
        mu_p = P.mean(dim=0, keepdim=True)
        Pc = P - mu_p
        Tc = M - mu_p
        Pn = Pc / Pc.norm(dim=1, keepdim=True).clamp(min=1e-12)
        Tn = Tc / Tc.norm(dim=1, keepdim=True).clamp(min=1e-12)
        C = (Tn @ Pn.T).numpy()
        best_idx = np.argmax(C, axis=1)
        best_vals = [float(C[i, best_idx[i]]) for i in range(L)]
        pred_parents = [int(parent_indices[int(j)]) for j in best_idx]
        p_mean_cos = round(float(np.mean(best_vals)), 4)
        p_segs, recipe_str = _compress_parent_recipe(layer_indices, pred_parents, best_vals)

        # Continuity-aware splice test:
        #  - Missing interior or terminal parent norms are incomplete coverage, NOT splicing:
        #    * Shared-layer reuse counts ONLY verified high-cosine alignments (cos >= 0.85) for layers present in parent_set.
        #    * Sustained diagonal segments are derived ONLY from verified high-cosine alignments on shared parent_set indices,
        #      so low-cosine or missing-index guesses can never fabricate a fake off-diagonal splice segment.
        #    * Genuine depth expansion beyond max(parent_indices) requires multiple distinct high-cosine (>= 0.85) parent
        #      matches (>= 3 for L >= 16, else >= 2), distinguishing real layer upscaling from missing terminal norms.
        parent_set = set(parent_indices)
        present_verified = [
            (tl, pl, cv)
            for tl, pl, cv in zip(layer_indices, pred_parents, best_vals)
            if tl in parent_set and cv >= 0.85
        ]
        present_verified_preds = [pl for _, pl, _ in present_verified]
        n_reused = len(present_verified_preds) - len(set(present_verified_preds))
        min_reuse = 4 if len(present_verified_preds) >= 16 else 2
        if present_verified:
            pv_segs, _ = _compress_parent_recipe(
                [tl for tl, _, _ in present_verified],
                [pl for _, pl, _ in present_verified],
                [cv for _, _, cv in present_verified],
            )
            sustained = [s for s in pv_segs if s.length >= 3 and s.mean_cos >= 0.85]
        else:
            sustained = []
        distinct_sustained_diags = {s.parent_start - s.target_start for s in sustained}
        max_parent_idx = max(parent_indices)
        extra_verified_parents = {
            pl
            for tl, pl, cv in zip(layer_indices, pred_parents, best_vals)
            if tl > max_parent_idx and cv >= 0.85
        }
        min_extra_distinct = 3 if L >= 16 else 2
        depth_expanded = len(extra_verified_parents) >= min_extra_distinct
        is_spliced = bool(
            p_mean_cos >= 0.85
            and (
                depth_expanded
                or n_reused >= min_reuse
                or len(distinct_sustained_diags) >= 2
            )
        )

    min_run_gate = 4 if L >= 16 else 3
    if bands or (len(seams) >= 1 and clone_pairs >= min_run_gate) or is_spliced is True:
        verdict = "DEPTH_UPSCALED_OR_FRANKENMERGE"
        issues.append("DEPTH_UPSCALED_OR_FRANKENMERGE")
    elif seams:
        verdict = "ANOMALOUS_INTERIOR_SEAM"
        issues.append("ANOMALOUS_INTERIOR_SEAM")
    elif (heterogeneous or is_periodic_hybrid or is_structural_hybrid) and parent_vectors is None:
        verdict = "HETEROGENEOUS_HYBRID_SKIPPED"
    else:
        verdict = "MONOLITHIC_IN_SAMPLE"

    return AnatomyReport(
        target=target_name,
        parent=parent_name,
        verdict=verdict,
        n_layers=L,
        hidden_dim=D,
        norm_keys_mode=norm_keys_mode,
        median_adj_centered_cos=round(med_adj, 4) if med_adj is not None else None,
        min_interior_adj_centered_cos=round(min_int_val, 4) if min_int_val is not None else None,
        min_interior_seam_layer=min_int_layer,
        sharp_interior_seams=seams,
        cloned_bands=bands[:10],
        n_nonlocal_clone_pairs=clone_pairs,
        parent_n_layers=p_n_layers,
        parent_mean_best_cos=p_mean_cos,
        recovered_recipe=recipe_str,
        parent_segments=p_segs[:20],
        predicted_parent_layers=pred_parents,
        is_parent_recipe_spliced=is_spliced,
        issue_tags=issues,
    )


def _load_norm_matrix(
    src: _ArchSource,
) -> tuple[list[int], torch.Tensor, str, float, list[int] | None, bool, list[str]]:
    """Load per-layer norm matrix.

    Returns ``(layers, matrix, mode, mb, heterogeneous_widths_if_any, extra_nonfinite, warnings)``.
    """
    layers, key_map, mode, extra_keys = _discover_layer_norm_keys(src.tensor_names, target_desc=src.target)
    warnings: list[str] = []
    if not layers:
        return [], torch.empty((0, 0)), mode, 0.0, None, False, warnings

    if extra_keys:
        warnings.append(
            f"Incomplete paired norm coverage in {src.target}; aligned on {mode} across {len(layers)} layers."
        )

    all_keys = [k for l in layers for k in key_map[l]]
    tensors, mb = src.load_tensors(all_keys, preserve_f64=True)
    extra_nonfinite = False
    component_widths: set[int] = set()
    if extra_keys:
        extra_t, extra_mb = src.load_tensors(extra_keys, preserve_f64=True)
        mb += extra_mb
        for tv in extra_t.values():
            component_widths.add(int(tv.numel()))
            if not bool(torch.isfinite(tv).all().item()):
                extra_nonfinite = True

    vecs = []
    kept_layers = []
    for l in layers:
        ks = key_map[l]
        if all(k in tensors for k in ks):
            parts = [tensors[k].double().reshape(-1) for k in ks]
            for part in parts:
                component_widths.add(int(part.numel()))
                if not bool(torch.isfinite(part).all().item()):
                    extra_nonfinite = True
            v = torch.cat(parts, dim=0)
            vecs.append(v)
            kept_layers.append(l)

    if not vecs:
        return [], torch.empty((0, 0)), mode, mb, None, extra_nonfinite, warnings

    if len(component_widths) > 1:
        return kept_layers, torch.empty((0, 0)), mode, mb, sorted(component_widths), extra_nonfinite, warnings

    # Note any missing layer index gaps (e.g. L9 missing between L0..L19)
    expected_layers = set(range(kept_layers[0], kept_layers[-1] + 1))
    missing = sorted(expected_layers - set(kept_layers))
    if missing:
        warnings.append(f"Missing layer norm indices in {src.target}: {missing[:10]}")

    return kept_layers, torch.stack(vecs, dim=0), mode, mb, None, extra_nonfinite, warnings


def anatomy_hf(
    target: str,
    *,
    parent: str | None = None,
    revision: str = "main",
    parent_revision: str = "main",
    gguf_file: str | None = None,
    parent_gguf_file: str | None = None,
) -> AnatomyReport:
    """Run zero-download Layer-Assembly Tomography on a HF repo or local checkpoint."""
    t0 = time.time()
    t_src = _ArchSource(target, revision=revision, gguf_file=gguf_file)
    t_layers, t_mat, t_mode, t_mb, t_bad_widths, t_extra_nf, warnings = _load_norm_matrix(t_src)

    p_layers: list[int] | None = None
    p_mat: torch.Tensor | None = None
    p_mode: str = "none"
    p_mb = 0.0
    p_src: _ArchSource | None = None
    p_bad_widths: list[int] | None = None
    p_extra_nf = False
    if parent is not None:
        p_src = _ArchSource(parent, revision=parent_revision, gguf_file=parent_gguf_file)
        p_layers, p_mat, p_mode, p_mb, p_bad_widths, p_extra_nf, p_warn = _load_norm_matrix(p_src)
        warnings.extend(p_warn)

    # Check non-finite and intra-checkpoint width mismatches BEFORE any paired/single alignment!
    if t_extra_nf or p_extra_nf or (t_mat.numel() > 0 and not bool(torch.isfinite(t_mat).all().item())) or (
        p_mat is not None and p_mat.numel() > 0 and not bool(torch.isfinite(p_mat).all().item())
    ):
        return AnatomyReport(
            target=target,
            parent=parent,
            verdict="NON_FINITE_WEIGHTS",
            n_layers=len(t_layers),
            hidden_dim=int(t_mat.shape[1]) if t_mat.ndim == 2 and t_mat.numel() > 0 else 0,
            norm_keys_mode=t_mode,
            median_adj_centered_cos=None,
            min_interior_adj_centered_cos=None,
            min_interior_seam_layer=None,
            parent_n_layers=len(p_layers) if p_layers is not None else None,
            issue_tags=["NON_FINITE_WEIGHTS"],
            target_commit=t_src.resolved_commit,
            parent_commit=p_src.resolved_commit if p_src is not None else None,
            coverage={
                "source_kind": t_src.kind,
                "parent_kind": p_src.kind if p_src is not None else None,
                "layers_sampled": len(t_layers),
                "parent_layers_sampled": len(p_layers) if p_layers is not None else 0,
                "norm_keys_mode": t_mode,
                "warnings": warnings,
                "streamed_mb": round(t_mb + p_mb, 3),
            },
            elapsed_sec=round(time.time() - t0, 2),
        )

    if t_bad_widths is not None or p_bad_widths is not None:
        tag = (
            f"SHAPE_MISMATCH(heterogeneous_target_norm_widths({t_bad_widths}))"
            if t_bad_widths is not None
            else f"SHAPE_MISMATCH(heterogeneous_parent_norm_widths({p_bad_widths}))"
        )
        return AnatomyReport(
            target=target,
            parent=parent,
            verdict="SHAPE_MISMATCH",
            n_layers=len(t_layers),
            hidden_dim=0,
            norm_keys_mode=t_mode,
            median_adj_centered_cos=None,
            min_interior_adj_centered_cos=None,
            min_interior_seam_layer=None,
            parent_n_layers=len(p_layers) if p_layers is not None else None,
            issue_tags=[tag],
            target_commit=t_src.resolved_commit,
            parent_commit=p_src.resolved_commit if p_src is not None else None,
            coverage={
                "source_kind": t_src.kind,
                "parent_kind": p_src.kind if p_src is not None else None,
                "layers_sampled": len(t_layers),
                "parent_layers_sampled": len(p_layers) if p_layers is not None else 0,
                "norm_keys_mode": t_mode,
                "warnings": warnings,
                "streamed_mb": round(t_mb + p_mb, 3),
            },
            elapsed_sec=round(time.time() - t0, 2),
        )

    # Strictly extract primary input-norm half whenever one side is paired and the other is single
    # (unconditionally, so paired 64+64 vs single 128 becomes 64 vs 128 -> SHAPE_MISMATCH!).
    if p_mat is not None and t_mat.ndim == 2 and p_mat.ndim == 2 and t_mat.shape[0] > 0 and p_mat.shape[0] > 0:
        if t_mode in _PAIRED_NORM_MODES and p_mode in _SINGLE_NORM_MODES and t_mat.shape[1] % 2 == 0:
            t_mat = t_mat[:, : t_mat.shape[1] // 2]
            warnings.append(f"Aligned paired target norms ({t_mode}) to primary input norm to match single-norm parent ({p_mode}).")
        elif p_mode in _PAIRED_NORM_MODES and t_mode in _SINGLE_NORM_MODES and p_mat.shape[1] % 2 == 0:
            p_mat = p_mat[:, : p_mat.shape[1] // 2]
            warnings.append(f"Aligned paired parent norms ({p_mode}) to primary input norm to match single-norm target ({t_mode}).")

    # Collect zero-extra-HTTP-byte tensor shapes when already loaded locally (blocks 1x1 dummy tensor spoofing)
    t_shapes: dict[str, list[int]] | None = None
    if t_src.local_store is not None:
        t_shapes = {}
        for k_t in t_src.tensor_names:
            meta_t = t_src.local_store.get_tensor_meta(k_t)
            if meta_t is not None:
                t_shapes[k_t] = meta_t[1]
    elif t_src.remote_idx is not None and not t_src.remote_idx.is_sharded and t_src.remote_idx.single_header is not None:
        t_shapes = {
            k_t: [int(d) for d in info_t["shape"]]
            for k_t, info_t in t_src.remote_idx.single_header.items()
            if k_t != "__metadata__" and isinstance(info_t, dict) and "shape" in info_t
        }
    elif t_src.gguf_parsed is not None:
        t_shapes = {k_t: list(v_t[0]) for k_t, v_t in t_src.gguf_parsed.get("tensors", {}).items()}

    t_layer_types, t_type_mods = _infer_structural_layer_types(
        t_src.tensor_names, t_layers, config=t_src.config, tensor_shapes=t_shapes
    )
    type_counts, n_type_transitions, is_struct_hybrid = _evaluate_structural_hybrid(
        t_layers, t_layer_types, t_type_mods
    )

    report = analyze_layer_anatomy(
        t_layers,
        t_mat,
        target_name=target,
        norm_keys_mode=t_mode,
        parent_indices=p_layers,
        parent_vectors=p_mat,
        parent_name=parent,
        layer_types=t_layer_types,
        type_module_sets=t_type_mods,
    )
    report.target_commit = t_src.resolved_commit
    report.parent_commit = p_src.resolved_commit if p_src is not None else None
    report.elapsed_sec = round(time.time() - t0, 2)
    report.coverage = {
        "source_kind": t_src.kind,
        "parent_kind": p_src.kind if p_src is not None else None,
        "layers_sampled": len(t_layers),
        "parent_layers_sampled": len(p_layers) if p_layers is not None else 0,
        "norm_keys_mode": t_mode,
        "heterogeneous_layer_types_suspected": bool(
            report.verdict == "HETEROGENEOUS_HYBRID_SKIPPED"
            or is_struct_hybrid
            or (report.median_adj_centered_cos is not None and report.median_adj_centered_cos < 0.70 and report.n_layers >= 6)
        ),
        "structural_layer_types": {
            "n_types": len(type_counts),
            "transitions": n_type_transitions,
            "is_structural_hybrid": is_struct_hybrid,
            "counts": sorted(type_counts.values(), reverse=True),
        },
        "warnings": warnings,
        "streamed_mb": round(t_mb + p_mb, 3),
    }
    return report


# ---------------------------------------------------------------------------
# 2. WEIGHT-SPACE CRYSTALLOGRAPHY (crystal_hf)
# ---------------------------------------------------------------------------

@dataclass
class CrystalTensorRecord:
    key: str
    native_dtype: str
    slice_shape: list[int]
    med_u32: float | None
    med_u64: float | None
    p10_u32: float | None
    zero_frac: float
    lsb0_pct: float | None
    lsb0_z: float | None
    non_finite_count: int
    tensor_verdict: str
    tensor_shape: list[int] | None = None


@dataclass
class CrystalReport:
    target: str
    verdict: str
    declared_storage: str
    agg_med_u32: float | None
    agg_med_u64: float | None
    agg_lsb0_pct: float | None
    agg_lsb0_z: float | None
    tensors: list[CrystalTensorRecord] = field(default_factory=list)
    issue_tags: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    target_commit: str | None = None
    coverage: dict[str, Any] = field(default_factory=dict)
    elapsed_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def analyze_tensor_crystallography(
    raw_bytes: bytes,
    native_dtype: str,
    shape: list[int],
    *,
    key: str = "tensor",
) -> CrystalTensorRecord:
    """Analyze native raw bytes of a 2D tensor slice for precision-laundering lattice artifacts."""
    if native_dtype in ("U32", "I32", "U8", "I8"):
        return CrystalTensorRecord(
            key=key,
            native_dtype=native_dtype,
            slice_shape=[int(d) for d in shape],
            med_u32=None,
            med_u64=None,
            p10_u32=None,
            zero_frac=0.0,
            lsb0_pct=None,
            lsb0_z=None,
            non_finite_count=0,
            tensor_verdict="NATIVE_QUANTIZED",
        )

    w = decode_safetensors_tensor(raw_bytes, native_dtype, shape)
    if w.numel() == 0:
        return CrystalTensorRecord(
            key=key,
            native_dtype=native_dtype,
            slice_shape=[int(d) for d in shape],
            med_u32=None,
            med_u64=None,
            p10_u32=None,
            zero_frac=0.0,
            lsb0_pct=None,
            lsb0_z=None,
            non_finite_count=0,
            tensor_verdict="EMPTY_TENSOR",
        )

    n_bad = int((~torch.isfinite(w)).sum().item())
    if n_bad > 0:
        return CrystalTensorRecord(
            key=key,
            native_dtype=native_dtype,
            slice_shape=[int(d) for d in shape],
            med_u32=None,
            med_u64=None,
            p10_u32=None,
            zero_frac=0.0,
            lsb0_pct=None,
            lsb0_z=None,
            non_finite_count=n_bad,
            tensor_verdict="NON_FINITE_WEIGHTS",
        )

    # Native FP8 checked for finiteness above; honest native quantization is not laundered!
    if native_dtype in ("F8_E4M3", "F8_E5M2"):
        return CrystalTensorRecord(
            key=key,
            native_dtype=native_dtype,
            slice_shape=[int(d) for d in shape],
            med_u32=None,
            med_u64=None,
            p10_u32=None,
            zero_frac=round(float((w == 0.0).float().mean().item()), 4),
            lsb0_pct=None,
            lsb0_z=None,
            non_finite_count=0,
            tensor_verdict="NATIVE_QUANTIZED",
        )

    vals = w.numpy().reshape(-1)
    zero_frac = float((vals == 0.0).mean())

    # Evaluate degeneracy across the ENTIRE fetched slice (exact O(N) vectorized check for <=2 distinct values,
    # never truncated to a prefix that could be zero-padded at realistic widths like [256, 4096]!).
    if len(vals) >= 32:
        v0 = vals[0]
        diff1 = vals != v0
        if not bool(diff1.any()):
            n_uniq_all = 1
        else:
            v1 = vals[int(np.argmax(diff1))]
            diff2 = diff1 & (vals != v1)
            n_uniq_all = 2 if not bool(diff2.any()) else 3
        if n_uniq_all <= 2 or float(np.std(vals)) <= 1e-12:
            u_val = float(min(n_uniq_all, 2))
            return CrystalTensorRecord(
                key=key,
                native_dtype=native_dtype,
                slice_shape=[int(d) for d in shape],
                med_u32=u_val,
                med_u64=u_val,
                p10_u32=u_val,
                zero_frac=round(zero_frac, 4),
                lsb0_pct=None,
                lsb0_z=None,
                non_finite_count=0,
                tensor_verdict="SPARSE_OR_PRUNED" if zero_frac >= 0.25 else "CONSTANT_OR_DEGENERATE",
            )

    # Remove zeros across the ENTIRE fetched slice FIRST, then sample contiguous non-zero blocks evenly
    # across the slice so leading/trailing zero padding or partial pruning < 25% can never mask laundering!
    nz_all = vals[vals != 0.0]
    n32 = len(nz_all) // 32
    n64 = len(nz_all) // 64
    med_u32: float | None = None
    p10_u32: float | None = None
    med_u64: float | None = None
    if n32 >= 8:
        b32 = nz_all[: n32 * 32].reshape(n32, 32)
        if n32 > 2048:
            b32 = b32[np.linspace(0, n32 - 1, 2048, dtype=np.int64)]
        u32_arr = np.array([len(np.unique(r)) for r in b32], dtype=np.float64)
        med_u32 = round(float(np.median(u32_arr)), 1)
        p10_u32 = round(float(np.percentile(u32_arr, 10)), 1)
    if n64 >= 8:
        b64 = nz_all[: n64 * 64].reshape(n64, 64)
        if n64 > 1024:
            b64 = b64[np.linspace(0, n64 - 1, 1024, dtype=np.int64)]
        u64_arr = np.array([len(np.unique(r)) for r in b64], dtype=np.float64)
        med_u64 = round(float(np.median(u64_arr)), 1)

    # Mantissa LSB-0 parity directly from raw native uint16 bytes (BF16 / F16); filter valid non-zeros before capping
    lsb0_pct: float | None = None
    lsb0_z: float | None = None
    if native_dtype in ("BF16", "F16") and len(raw_bytes) >= 2:
        u = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(-1)
        if native_dtype == "BF16":
            exp = (u >> 7) & 0xFF
            m = u & 0x7F
            valid = (exp > 0) & (exp < 255)
        else:
            exp = (u >> 10) & 0x1F
            m = u & 0x3FF
            valid = (exp > 0) & (exp < 31)
        m_nz = m[valid][:1_000_000]
        if len(m_nz) >= 1024:
            p_even = float((m_nz % 2 == 0).mean())
            lsb0_pct = round(100.0 * p_even, 2)
            lsb0_z = round((p_even - 0.5) / math.sqrt(0.25 / len(m_nz)), 2)

    if zero_frac >= 0.25:
        verdict = "SPARSE_OR_PRUNED"
    elif med_u32 is None:
        verdict = "INSUFFICIENT_SAMPLES"
    elif med_u32 <= 17.5:
        verdict = "LAUNDERED_4BIT"
    elif med_u64 is not None and med_u32 <= 28.5 and med_u64 <= 49.0:
        verdict = "LAUNDERED_FP8_BLOCKWISE"
    elif (
        native_dtype == "BF16"
        and lsb0_pct is not None
        and lsb0_z is not None
        and lsb0_pct >= 53.5
        and lsb0_z >= 10.0
    ):
        verdict = "BF16_GRID_COARSENED_OR_AVERAGED"
    else:
        verdict = "GENUINE_FLOATING_POINT"

    return CrystalTensorRecord(
        key=key,
        native_dtype=native_dtype,
        slice_shape=[int(d) for d in shape],
        med_u32=med_u32,
        med_u64=med_u64,
        p10_u32=p10_u32,
        zero_frac=round(zero_frac, 4),
        lsb0_pct=lsb0_pct,
        lsb0_z=lsb0_z,
        non_finite_count=0,
        tensor_verdict=verdict,
    )


_MOE_EXPERT_OUT_LEAVES = frozenset(
    {"down_proj", "w2", "wo", "fc2", "c_proj", "out_proj", "output_linear"}
)
_MOE_EXPERT_ALL_LEAVES = _MOE_EXPERT_OUT_LEAVES | frozenset({"gate_up_proj", "w1_w3"})


def _is_moe_expert_crystal_key(key: str) -> bool:
    kl = key.lower()
    if any(b in kl for b in ("_bias", ".bias", "biases", "scale", "qzeros", "router.", "_blocks", "_scales")):
        return False
    parts = kl.split(".")
    if "experts" in parts:
        idx = parts.index("experts")
        tail = parts[idx + 1 :]
        if tail and tail[-1] == "weight":
            tail = tail[:-1]
        elif tail and tail[-1] in ("qweight", "bias", "scales", "biases"):
            return False
        # Packed 3D: experts.<leaf>[.weight]  OR  per-expert: experts.<id>.<leaf>[.weight]
        # OR DBRX-style: experts.mlp.<leaf>[.weight]
        if len(tail) == 1 and tail[0] in _MOE_EXPERT_ALL_LEAVES:
            return True
        if len(tail) == 2 and (tail[0].isdigit() or tail[0] == "mlp") and tail[1] in _MOE_EXPERT_ALL_LEAVES:
            return True
        return False
    # SwitchMLP (e.g. MLX / Qwen3-MoE switch_mlp.down_proj)
    if "switch_mlp" in parts:
        idx = parts.index("switch_mlp")
        tail = parts[idx + 1 :]
        if tail and tail[-1] == "weight":
            tail = tail[:-1]
        if len(tail) == 1 and tail[0] in _MOE_EXPERT_ALL_LEAVES:
            return True
    # GraniteMoE / packed MoE output projection without an `experts` segment
    if ("block_sparse_moe" in parts or "moe" in parts):
        tail = parts[-2:] if parts[-1] == "weight" else parts[-1:]
        if tail and tail[0] == "output_linear":
            return True
    return False


def _moe_key_sort_tuple(key: str) -> tuple[int, int, str]:
    """Prefer output-projection expert weights and lowest numeric expert index (e.g. expert 0)."""
    parts = key.lower().split(".")
    leaf = parts[-2] if (len(parts) >= 2 and parts[-1] == "weight") else parts[-1]
    is_out = 0 if leaf in _MOE_EXPERT_OUT_LEAVES else 1
    exp_idx = 0
    if "experts" in parts:
        idx = parts.index("experts")
        if idx + 1 < len(parts) and parts[idx + 1].isdigit():
            exp_idx = int(parts[idx + 1])
    return (is_out, exp_idx, key)


def _pick_crystal_keys(
    tensor_names: list[str],
    layers: list[int] | None = None,
    n_samples: int = 3,
) -> list[str]:
    text_names = [
        k for k in tensor_names
        if not any(tok in k.lower() for tok in ("vision_tower", "vision_model", "visual.", "audio_tower", "audio_model"))
        and "scale" not in k.lower()
        and "qzeros" not in k.lower()
        and "biases" not in k.lower()
        and not k.lower().endswith("_bias")
        and not k.lower().endswith(".bias")
    ]
    preferred = [
        k for k in text_names
        if any(
            s in k
            for s in (
                ".self_attn.o_proj.weight",
                ".self_attn.o_proj.qweight",
                ".mlp.down_proj.weight",
                ".mlp.down_proj.qweight",
                ".mixer.out_proj.weight",
                ".attn_output.weight",
                ".ffn_down.weight",
            )
        )
        or _is_moe_expert_crystal_key(k)
    ]
    pool = preferred if preferred else [
        k for k in text_names
        if (k.endswith(".weight") or k.endswith(".qweight"))
        and "norm" not in k.lower()
        and "embed" not in k.lower()
        and "lm_head" not in k.lower()
    ]
    if not pool:
        return []

    layer_pat = re.compile(r"(?:layers|blk|h)\.(\d+)\.")
    by_layer: dict[int, list[str]] = {}
    for k in pool:
        m = layer_pat.search(k)
        if m:
            by_layer.setdefault(int(m.group(1)), []).append(k)

    if by_layer:
        avail = sorted(by_layer.keys())
        if layers is not None:
            chosen_ls = [l for l in layers if l in by_layer]
        elif len(avail) <= n_samples:
            chosen_ls = avail
        else:
            idxs = [int(round((i + 1) * (len(avail) - 1) / (n_samples + 1))) for i in range(n_samples)]
            chosen_ls = list(dict.fromkeys(avail[ix] for ix in idxs))
        out = []
        for l in chosen_ls:
            cands = sorted(by_layer[l])
            moe_cands = [c for c in cands if _is_moe_expert_crystal_key(c)]
            moe_set = set(moe_cands)
            o_cands = [c for c in cands if c not in moe_set and ("o_proj" in c or "attn_output" in c or "out_proj" in c)]
            if o_cands:
                out.append(o_cands[0])
                # On MoE checkpoints, ALSO sample an expert matrix so ~5% BF16 attention cannot hide >90% laundered experts!
                if moe_cands:
                    moe_cands.sort(key=_moe_key_sort_tuple)
                    out.append(moe_cands[0])
            elif moe_cands:
                moe_cands.sort(key=_moe_key_sort_tuple)
                out.append(moe_cands[0])
            else:
                out.append(cands[0])
        return out

    pool.sort()
    if len(pool) <= n_samples:
        return pool
    idxs = [int(round((i + 1) * (len(pool) - 1) / (n_samples + 1))) for i in range(n_samples)]
    return list(dict.fromkeys(pool[ix] for ix in idxs))


def crystal_hf(
    target: str,
    *,
    layers: list[int] | None = None,
    revision: str = "main",
    gguf_file: str | None = None,
    max_rows: int = 256,
) -> CrystalReport:
    """Run blind (~1–7 MB) Weight-Space Crystallography on a HF repo or local checkpoint."""
    if max_rows <= 0:
        raise ValueError(f"max_rows must be > 0, got {max_rows}")
    t0 = time.time()
    src = _ArchSource(target, revision=revision, gguf_file=gguf_file)
    issues: list[str] = []
    notes: list[str] = []
    records: list[CrystalTensorRecord] = []
    total_mb = 0.0

    keys = _pick_crystal_keys(src.tensor_names, layers=layers, n_samples=3)

    if src.kind in ("hf_gguf", "local_gguf") and src.gguf_parsed is not None:
        for k in keys:
            dims, ttype, _ = src.gguf_parsed["tensors"][k]
            dt_name = GGML_TYPE_NAMES.get(ttype, f"type_{ttype}")
            if ttype not in (0, 1, 30):
                # Explicitly quantized GGUF tensor (Q4_K, Q8_0, etc.): honest native quantization!
                records.append(
                    CrystalTensorRecord(
                        key=k,
                        native_dtype=f"GGUF:{dt_name}",
                        slice_shape=[int(d) for d in reversed(dims)],
                        med_u32=None,
                        med_u64=None,
                        p10_u32=None,
                        zero_frac=0.0,
                        lsb0_pct=None,
                        lsb0_z=None,
                        non_finite_count=0,
                        tensor_verdict="NATIVE_QUANTIZED",
                    )
                )
                continue
            if len(dims) != 2:
                continue
            if int(dims[0]) == 0 or int(dims[1]) == 0:
                records.append(analyze_tensor_crystallography(b"", dt_name, [int(dims[1]), int(dims[0])], key=k))
                continue
            cols = max(int(dims[0]), 1)
            take = min(int(dims[1]), int(max_rows), max(1, 1_200_000 // cols))
            raw, g_dt, sl_shape, mb = fetch_gguf_float_slice_raw(src.gguf_parsed, k, max_rows=take)
            total_mb += mb
            records.append(analyze_tensor_crystallography(raw, g_dt, sl_shape, key=k))
    else:
        for k in keys:
            # Inspect per tensor so mixed AWQ/MLX + floating-point checkpoints still audit floating tensors!
            if src.is_tensor_awq(k):
                bits, gs, ver = awq_quant_params(src.config)
                records.append(
                    CrystalTensorRecord(
                        key=k,
                        native_dtype=f"AWQ-{bits}bit-{ver}(gs={gs})",
                        slice_shape=src.get_shape(k) or [],
                        med_u32=None,
                        med_u64=None,
                        p10_u32=None,
                        zero_frac=0.0,
                        lsb0_pct=None,
                        lsb0_z=None,
                        non_finite_count=0,
                        tensor_verdict="NATIVE_QUANTIZED",
                    )
                )
                continue
            if src.is_tensor_mlx(k):
                records.append(
                    CrystalTensorRecord(
                        key=k,
                        native_dtype="MLX-affine",
                        slice_shape=src.get_shape(k) or [],
                        med_u32=None,
                        med_u64=None,
                        p10_u32=None,
                        zero_frac=0.0,
                        lsb0_pct=None,
                        lsb0_z=None,
                        non_finite_count=0,
                        tensor_verdict="NATIVE_QUANTIZED",
                    )
                )
                continue
            shape = src.get_shape(k)
            if shape is None or len(shape) not in (2, 3):
                continue
            orig_shape = [int(d) for d in shape]
            if len(orig_shape) == 3 and orig_shape[0] > 1 and orig_shape[1] > 0 and orig_shape[2] > 0:
                # Packed 3D MoE tensor [E, R, C]: sample evenly across up to 4 experts so laundering
                # hidden in non-zero experts (e.g. expert 0 genuine, experts 1..E-1 laundered) cannot evade!
                n_e, r_e, c_e = orig_shape
                rows_tot = n_e * r_e
                take_tot = min(rows_tot, int(max_rows), max(1, 1_200_000 // c_e))
                ex_idxs = list(dict.fromkeys(int(x) for x in np.linspace(0, n_e - 1, min(n_e, 4), dtype=np.int64)))
                per_ex = max(1, min(r_e, take_tot // len(ex_idxs)))
                ex_recs: list[CrystalTensorRecord] = []
                raw_parts: list[bytes] = []
                dt_seen = ""
                rows_seen = 0
                for ei in ex_idxs:
                    raw_e, dt_e, sl_e, mb_e = src.load_slice_raw(k, max_rows=per_ex, row_offset=ei * r_e)
                    total_mb += mb_e
                    dt_seen = dt_e
                    if per_ex * c_e >= 512:
                        rec_e = analyze_tensor_crystallography(raw_e, dt_e, sl_e, key=k)
                        rec_e.tensor_shape = orig_shape
                        ex_recs.append(rec_e)
                    else:
                        raw_parts.append(raw_e)
                        rows_seen += int(sl_e[0])
                if ex_recs:
                    _sev = {
                        "NON_FINITE_WEIGHTS": 9,
                        "EMPTY_TENSOR": 8,
                        "LAUNDERED_4BIT": 7,
                        "LAUNDERED_FP8_BLOCKWISE": 6,
                        "BF16_GRID_COARSENED_OR_AVERAGED": 5,
                        "SPARSE_OR_PRUNED": 4,
                        "CONSTANT_OR_DEGENERATE": 3,
                        "NATIVE_QUANTIZED": 2,
                        "GENUINE_FLOATING_POINT": 1,
                        "INSUFFICIENT_SAMPLES": 0,
                    }
                    ex_recs.sort(
                        key=lambda rec: (
                            _sev.get(rec.tensor_verdict, 0),
                            -(rec.med_u32 if rec.med_u32 is not None else 1e9),
                        ),
                        reverse=True,
                    )
                    records.append(ex_recs[0])
                else:
                    rec_c = analyze_tensor_crystallography(b"".join(raw_parts), dt_seen, [rows_seen, c_e], key=k)
                    rec_c.tensor_shape = orig_shape
                    records.append(rec_c)
            else:
                rows_tot = orig_shape[0] if len(orig_shape) == 2 else orig_shape[0] * orig_shape[1]
                cols = max(orig_shape[-1], 1)
                take = min(rows_tot, int(max_rows), max(1, 1_200_000 // cols)) if rows_tot > 0 else 0
                raw, dt_name, sl_shape, mb = src.load_slice_raw(k, max_rows=take, row_offset=0)
                total_mb += mb
                rec = analyze_tensor_crystallography(raw, dt_name, sl_shape, key=k)
                rec.tensor_shape = orig_shape
                records.append(rec)

    if not records:
        return CrystalReport(
            target=target,
            verdict="INSUFFICIENT_TENSORS",
            declared_storage="unknown",
            agg_med_u32=None,
            agg_med_u64=None,
            agg_lsb0_pct=None,
            agg_lsb0_z=None,
            target_commit=src.resolved_commit,
            coverage={"source_kind": src.kind, "tensors_sampled": 0, "streamed_mb": round(total_mb, 3)},
            elapsed_sec=round(time.time() - t0, 2),
        )

    dtypes = sorted({r.native_dtype for r in records})
    declared = ",".join(dtypes)
    non_quant = [r for r in records if r.tensor_verdict != "NATIVE_QUANTIZED"]
    u32s = [
        r.med_u32
        for r in non_quant
        if r.med_u32 is not None and r.tensor_verdict not in ("SPARSE_OR_PRUNED", "CONSTANT_OR_DEGENERATE")
    ]
    u64s = [
        r.med_u64
        for r in non_quant
        if r.med_u64 is not None and r.tensor_verdict not in ("SPARSE_OR_PRUNED", "CONSTANT_OR_DEGENERATE")
    ]
    lsb0s = [r.lsb0_pct for r in non_quant if r.lsb0_pct is not None and r.native_dtype == "BF16"]
    lsb0zs = [r.lsb0_z for r in non_quant if r.lsb0_z is not None and r.native_dtype == "BF16"]

    agg_u32 = round(float(np.median(u32s)), 1) if u32s else None
    agg_u64 = round(float(np.median(u64s)), 1) if u64s else None
    agg_lsb0 = round(float(np.median(lsb0s)), 2) if lsb0s else None
    agg_lsb0_z = round(float(np.median(lsb0zs)), 2) if lsb0zs else None

    # Explicit per-tensor aggregate CI policy (any sampled defect propagates — never masked by median!)
    if any(r.tensor_verdict == "NON_FINITE_WEIGHTS" for r in records):
        issues.append("NON_FINITE_WEIGHTS")
        verdict = "NON_FINITE_WEIGHTS"
    elif any(r.tensor_verdict == "EMPTY_TENSOR" for r in records):
        issues.append("EMPTY_TENSOR")
        verdict = "EMPTY_TENSOR"
    elif any(r.tensor_verdict == "LAUNDERED_4BIT" for r in records):
        issues.append("LAUNDERED_4BIT")
        verdict = "LAUNDERED_4BIT"
        flagged = [r.key for r in records if r.tensor_verdict == "LAUNDERED_4BIT"]
        notes.append(
            f"Declared floating-point tensor(s) {flagged} exhibit 4-bit-like lattice cardinality "
            "(med u32 <= 17.5), consistent with dequantized 4-bit/GGUF/MLX weights re-saved in floating point."
        )
    elif any(r.tensor_verdict == "LAUNDERED_FP8_BLOCKWISE" for r in records):
        issues.append("LAUNDERED_FP8_BLOCKWISE")
        verdict = "LAUNDERED_FP8_BLOCKWISE"
        flagged = [r.key for r in records if r.tensor_verdict == "LAUNDERED_FP8_BLOCKWISE"]
        notes.append(
            f"Declared floating-point tensor(s) {flagged} exhibit blockwise-FP8 lattice cardinality "
            "(med u32 <= 28.5, u64 <= 49.0), consistent with FP8 (E4M3) weights dequantized into floating point."
        )
    elif not non_quant:
        verdict = "NATIVE_QUANTIZED"
        notes.append(f"All sampled tensors explicitly store native quantized storage: {declared}.")
    elif all(r.tensor_verdict == "SPARSE_OR_PRUNED" for r in non_quant):
        verdict = "SPARSE_OR_PRUNED_WEIGHTS"
        notes.append("High exact-zero fraction (>=25%) in sampled floating-point tensors; skipped precision-laundering alarm.")
    elif all(r.tensor_verdict in ("CONSTANT_OR_DEGENERATE", "SPARSE_OR_PRUNED") for r in non_quant):
        verdict = "CONSTANT_OR_DEGENERATE"
        notes.append("Sampled floating-point tensors are constant or near-constant (<=2 unique values).")
    elif not u32s:
        verdict = "INSUFFICIENT_SAMPLES"
        notes.append("Sampled floating-point slice(s) contained too few non-zero elements (<256) for lattice cardinality estimation.")
    elif any(r.tensor_verdict == "BF16_GRID_COARSENED_OR_AVERAGED" for r in non_quant):
        verdict = "BF16_GRID_COARSENED_OR_AVERAGED"
        notes.append(
            f"Genuine 16-bit lattice (u32={agg_u32}, u64={agg_u64}) with strong BF16 even-LSB bias "
            f"(LSB0={agg_lsb0}%, z={agg_lsb0_z}): consistent with FP16->BF16 casting OR equal-weight BF16 checkpoint averaging."
        )
    else:
        verdict = "GENUINE_FLOATING_POINT"

    # MoE coverage provenance notes (avoid misleading GENUINE_FLOATING_POINT when experts are native MXFP4 or unsampled)
    native_moe_block_keys = [
        k for k in src.tensor_names
        if ("experts" in k.lower() or "block_sparse_moe" in k.lower())
        and any(s in k.lower() for s in ("_blocks", "_scales", ".qweight"))
    ]
    all_moe_weight_keys = [k for k in src.tensor_names if _is_moe_expert_crystal_key(k)]
    sampled_moe_keys = [r.key for r in records if _is_moe_expert_crystal_key(r.key)]
    if native_moe_block_keys:
        notes.append(
            f"Checkpoint contains {len(native_moe_block_keys)} native quantized expert block/scale tensor(s) "
            f"(e.g. {native_moe_block_keys[0]!r}) excluded from floating-point crystallography; "
            "verdict applies to sampled floating-point tensors only."
        )
    elif all_moe_weight_keys and not sampled_moe_keys:
        notes.append(
            f"Checkpoint contains {len(all_moe_weight_keys)} MoE expert tensor(s) that were not sampled "
            f"(e.g. {all_moe_weight_keys[0]!r})."
        )
    if any(r.tensor_shape is not None and len(r.tensor_shape) == 3 and r.tensor_shape[0] > 4 for r in records):
        e_max = max(r.tensor_shape[0] for r in records if r.tensor_shape is not None and len(r.tensor_shape) == 3)
        notes.append(
            f"Packed 3D MoE tensors sampled 4 evenly spaced experts out of {e_max}; unsampled experts were not inspected."
        )
    if verdict in ("LAUNDERED_4BIT", "LAUNDERED_FP8_BLOCKWISE") and any(
        r.tensor_verdict not in ("LAUNDERED_4BIT", "LAUNDERED_FP8_BLOCKWISE") for r in records
    ):
        notes.append(
            "Aggregate u32/u64/LSB0 figures are medians across all sampled tensors (including non-laundered layers); "
            "per-tensor verdicts propagate any laundered tensor to the checkpoint verdict."
        )

    return CrystalReport(
        target=target,
        verdict=verdict,
        declared_storage=declared,
        agg_med_u32=agg_u32,
        agg_med_u64=agg_u64,
        agg_lsb0_pct=agg_lsb0,
        agg_lsb0_z=agg_lsb0_z,
        tensors=records,
        issue_tags=issues,
        notes=notes,
        target_commit=src.resolved_commit,
        coverage={
            "source_kind": src.kind,
            "gguf_file": src.gguf_file,
            "tensors_sampled": len(records),
            "keys_sampled": [r.key for r in records],
            "moe_expert_tensors_total": len(all_moe_weight_keys),
            "moe_expert_tensors_sampled": len(sampled_moe_keys),
            "native_quantized_expert_block_tensors": len(native_moe_block_keys),
            "streamed_mb": round(total_mb, 3),
        },
        elapsed_sec=round(time.time() - t0, 2),
    )


# ---------------------------------------------------------------------------
# 3. AWQ CALIBRATION-SCALE RECOVERY & GAUGE DE-FOLDING (awq_audit_hf)
# ---------------------------------------------------------------------------

def parse_imatrix_bytes(raw: bytes) -> dict[str, np.ndarray]:
    """Parse a llama.cpp ``.imatrix`` binary into ``{gguf_tensor_name: mean_sq_activation}``."""
    if len(raw) < 4:
        raise ValueError("Truncated imatrix binary (< 4 bytes)")
    pos = 0
    n_entries = struct.unpack_from("<i", raw, pos)[0]
    pos += 4
    if n_entries < 0 or n_entries > 1_000_000:
        raise ValueError(f"Invalid imatrix entry count: {n_entries}")
    out: dict[str, np.ndarray] = {}
    for _ in range(n_entries):
        if pos + 4 > len(raw):
            raise ValueError("Truncated imatrix entry header")
        nlen = struct.unpack_from("<i", raw, pos)[0]
        pos += 4
        if nlen < 0 or pos + nlen + 8 > len(raw):
            raise ValueError("Truncated imatrix entry name/counts")
        name = raw[pos : pos + nlen].decode("utf-8", errors="replace")
        pos += nlen
        ncall, nval = struct.unpack_from("<ii", raw, pos)
        pos += 8
        if ncall <= 0:
            raise ValueError(f"Invalid imatrix ncall={ncall} for {name} (must be > 0)")
        nbytes = 4 * nval
        if nval < 0 or pos + nbytes > len(raw):
            raise ValueError(f"Truncated imatrix payload for {name}")
        vals = np.frombuffer(raw, dtype=np.float32, count=nval, offset=pos).copy()
        pos += nbytes
        if not bool(np.isfinite(vals).all()) or bool((vals < 0).any()):
            raise ValueError(f"Invalid imatrix activation values (NaN/Inf or negative) for {name}")
        out[name] = vals / float(ncall)
    return out


@dataclass
class AwqProjRecord:
    projection: str
    r_shat_vs_stilde: float | None
    r_log_shat_vs_stilde: float | None
    raw_rel_diff_pct: float
    undone_rel_diff_pct: float
    drift_reduction_x: float


@dataclass
class AwqLayerRecord:
    layer: int
    n_valid_channels: int
    n_total_channels: int
    n_sign_flipped_channels: int
    s_hat_min: float | None
    s_hat_median: float | None
    s_hat_max: float | None
    s_hat_std: float | None
    r_log_shat_vs_imatrix_rms: float | None = None
    r_shat_vs_imatrix_rms: float | None = None
    projections: list[AwqProjRecord] = field(default_factory=list)
    missing_projections: list[str] = field(default_factory=list)


@dataclass
class AwqPairLayerRecord:
    layer: int
    n_valid_channels: int
    n_total_channels: int
    n_sign_flipped_channels: int
    n_one_sided_zero_channels: int
    log_ratio_std: float | None
    rel_max_diff: float | None
    norm_cosine: float | None


@dataclass
class AwqAuditReport:
    target: str
    reference: str
    mode: str  # "awq_vs_float" | "awq_vs_awq"
    verdict: str
    layers: list[AwqLayerRecord] = field(default_factory=list)
    pair_layers: list[AwqPairLayerRecord] = field(default_factory=list)
    mean_scale_r: float | None = None
    mean_drift_reduction_x: float | None = None
    mean_log_ratio_std: float | None = None
    issue_tags: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    target_commit: str | None = None
    reference_commit: str | None = None
    imatrix_commit: str | None = None
    coverage: dict[str, Any] = field(default_factory=dict)
    elapsed_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _select_sample_layers(avail: list[int], requested: list[int] | None, n_default: int = 3) -> list[int]:
    if not avail:
        return []
    if requested is not None:
        return [l for l in requested if l in set(avail)]
    if len(avail) <= n_default:
        return list(avail)
    fracs = [0.12, 0.50, 0.85] if n_default == 3 else [(i + 1) / (n_default + 1) for i in range(n_default)]
    idxs = [int(round(f * (len(avail) - 1))) for f in fracs]
    return list(dict.fromkeys(avail[ix] for ix in idxs))


_AWQ_PACKED_INT_DTYPES = frozenset({"I32", "U32"})
_AWQ_SCALE_FLOAT_DTYPES = frozenset({"F16", "BF16", "F32", "F64"})


def _validate_awq_triplet_headers(src: _ArchSource, qw_k: str, qz_k: str, sc_k: str, awq_gs: int) -> None:
    """Validate packed AutoAWQ 4-bit GEMM triplet dtypes & shapes strictly from safetensors headers."""
    qw_meta = src.get_tensor_meta(qw_k)
    qz_meta = src.get_tensor_meta(qz_k)
    sc_meta = src.get_tensor_meta(sc_k)
    if qw_meta is None or qz_meta is None or sc_meta is None:
        raise ValueError(f"Missing header metadata for AWQ triplet ({qw_k}, {qz_k}, {sc_k}) in {src.target}")
    qw_dt, qw_s = qw_meta
    qz_dt, qz_s = qz_meta
    sc_dt, sc_s = sc_meta
    if qw_dt not in _AWQ_PACKED_INT_DTYPES or qz_dt not in _AWQ_PACKED_INT_DTYPES:
        raise ValueError(
            f"Malformed AWQ GEMM packed tensor dtypes in {src.target} ({qw_k}={qw_dt}, {qz_k}={qz_dt}); "
            "expected integer I32/U32 packed tensors"
        )
    if sc_dt not in _AWQ_SCALE_FLOAT_DTYPES:
        raise ValueError(
            f"Malformed AWQ GEMM scales dtype in {src.target} ({sc_k}={sc_dt}); expected floating-point scales"
        )
    if len(qw_s) != 2 or len(qz_s) != 2 or len(sc_s) != 2:
        raise ValueError(
            f"Malformed AWQ GEMM tensor ranks in {src.target}: qweight={qw_s}, qzeros={qz_s}, scales={sc_s}"
        )
    in_f, packed_out = qw_s
    n_groups, out_f = sc_s
    if in_f <= 0 or packed_out <= 0 or n_groups <= 0 or out_f != packed_out * 8:
        raise ValueError(
            f"Incompatible AWQ GEMM shapes in {src.target}: qweight={qw_s}, qzeros={qz_s}, scales={sc_s}"
        )
    if qz_s != [n_groups, packed_out]:
        raise ValueError(
            f"Incompatible AWQ GEMM qzeros shape {qz_s} in {src.target} (expected {[n_groups, packed_out]})"
        )
    if awq_gs <= 0 or awq_gs * n_groups != in_f:
        raise ValueError(
            f"Incompatible AWQ group_size={awq_gs} for qweight={qw_s} and scales={sc_s} in {src.target}"
        )


def _discover_awq_triplets(src: _ArchSource) -> list[tuple[str, str, str]]:
    """Discover all packed AWQ ``(qweight, qzeros, scales)`` triplets and reject any partial/incomplete triplet."""
    name_set = set(src.tensor_names)
    bases: list[str] = []
    seen_bases: set[str] = set()
    for k in src.tensor_names:
        base: str | None = None
        if k.endswith(".qweight"):
            base = k[:-8]
        elif k.endswith(".qzeros"):
            base = k[:-7]
        elif k.endswith(".scales") and f"{k[:-7]}.biases" not in name_set:
            base = k[:-7]
        if base is not None and base not in seen_bases:
            seen_bases.add(base)
            bases.append(base)
    triplets: list[tuple[str, str, str]] = []
    for base in bases:
        qw, qz, sc = f"{base}.qweight", f"{base}.qzeros", f"{base}.scales"
        present = [k for k in (qw, qz, sc) if k in name_set]
        if len(present) < 3:
            missing = [k for k in (qw, qz, sc) if k not in name_set]
            raise ValueError(
                f"Incomplete AWQ packed triplet for {base!r} in {src.target}: missing {missing}"
            )
        triplets.append((qw, qz, sc))
    return triplets


def _validate_supported_awq(src: _ArchSource) -> None:
    bits, gs, ver = awq_quant_params(src.config)
    if bits != 4 or ver != "gemm":
        raise ValueError(
            f"Unsupported AWQ quantization format for {src.target} (bits={bits}, version={ver!r}); "
            "only 4-bit GEMM is supported"
        )
    triplets = _discover_awq_triplets(src)
    if not triplets:
        raise ValueError(f"Checkpoint {src.target} declares AWQ but contains no packed (qweight, qzeros, scales) triplets")
    # Local stores cache headers in memory (exhaustive check is <1ms); remote stores check the first triplet
    # up front (and sampled layer triplets are checked right after layer selection without extra shard fetches).
    to_check = triplets if src.local_store is not None else triplets[:1]
    for qw_k, qz_k, sc_k in to_check:
        _validate_awq_triplet_headers(src, qw_k, qz_k, sc_k, gs)


def _validate_awq_sampled_layer_headers(src: _ArchSource, lns: dict[int, str], sample_ls: list[int]) -> None:
    _, gs, _ = awq_quant_params(src.config)
    name_set = set(src.tensor_names)
    validated: set[tuple[str, str, str]] = set()
    for L in sample_ls:
        prefix_l = lns[L].rsplit(".input_layernorm.weight", 1)[0]
        for proj in ("q_proj", "k_proj", "v_proj"):
            req_w = f"{prefix_l}.self_attn.{proj}.weight"
            # 1) Validate the exact triplet the loader resolves (including multimodal suffix wrappers!)
            resolved = src.resolve_awq_triplet(req_w)
            if resolved is not None and resolved not in validated:
                _validate_awq_triplet_headers(src, resolved[0], resolved[1], resolved[2], gs)
                validated.add(resolved)
            # 2) Also validate any prefix/wrapper candidate bases matching this sampled layer & projection
            base = f"{prefix_l}.self_attn.{proj}"
            suffix_base = f"layers.{L}.self_attn.{proj}"
            cand_bases: list[str] = [
                base,
                base.removeprefix("model."),
                f"model.{base}" if not base.startswith("model.") else base,
            ]
            for k in src.tensor_names:
                low = k.lower()
                if any(tok in low for tok in ("vision_tower", "vision_model", "visual.", "audio_tower", "audio_model")):
                    continue
                for sfx in (".qweight", ".qzeros", ".scales"):
                    if k.endswith(sfx):
                        kb = k[: -len(sfx)]
                        if kb == suffix_base or kb.endswith("." + suffix_base):
                            cand_bases.append(kb)
            found_for_proj: list[tuple[str, str, str]] = []
            for cand_base in list(dict.fromkeys(cand_bases)):
                qw, qz, sc = f"{cand_base}.qweight", f"{cand_base}.qzeros", f"{cand_base}.scales"
                present = [k for k in (qw, qz, sc) if k in name_set]
                if 0 < len(present) < 3:
                    missing = [k for k in (qw, qz, sc) if k not in name_set]
                    raise ValueError(
                        f"Incomplete AWQ packed triplet for {cand_base!r} in {src.target}: missing {missing}"
                    )
                if len(present) == 3:
                    found_for_proj.append((qw, qz, sc))
                    if (qw, qz, sc) not in validated:
                        _validate_awq_triplet_headers(src, qw, qz, sc, gs)
                        validated.add((qw, qz, sc))
            if len(found_for_proj) > 1:
                raise ValueError(
                    f"Ambiguous duplicate AWQ packed aliases for layer {L} {proj} in {src.target}: "
                    f"{sorted(t[0] for t in found_for_proj)}"
                )


def _reject_unsupported_non_awq_format(src: _ArchSource) -> None:
    if src.kind in ("hf_gguf", "local_gguf"):
        raise ValueError(
            f"awq-hf requires safetensors checkpoints; GGUF source {src.target!r} is not supported."
        )
    if src.is_mlx:
        raise ValueError(
            f"Unsupported non-AWQ quantization format 'mlx' on {src.target}; "
            "compare an AutoAWQ 4-bit GEMM checkpoint against its floating-point parent or another AWQ checkpoint."
        )
    qcfg = src.config.get("quantization_config")
    if isinstance(qcfg, dict):
        qm = str(qcfg.get("quant_method") or "").strip().lower()
        if qm and qm != "awq":
            raise ValueError(
                f"Unsupported non-AWQ quantization format {qm!r} on {src.target}; "
                "compare an AutoAWQ 4-bit GEMM checkpoint against its floating-point parent or another AWQ checkpoint."
            )
    if any(k.endswith(".g_idx") for k in src.tensor_names):
        raise ValueError(
            f"Unsupported non-AWQ quantized checkpoint (GPTQ g_idx tensors) on {src.target}; "
            "compare an AutoAWQ 4-bit GEMM checkpoint against its floating-point parent or another AWQ checkpoint."
        )
    if not src.is_awq and any(k.endswith((".qweight", ".qzeros")) for k in src.tensor_names):
        raise ValueError(
            f"Incomplete or malformed packed AWQ tensors in {src.target} (found qweight/qzeros without a complete triplet)."
        )


def awq_audit_hf(
    target: str,
    reference: str,
    *,
    layers: list[int] | None = None,
    imatrix: str | None = None,
    revision: str = "main",
    reference_revision: str = "main",
) -> AwqAuditReport:
    """Recover AWQ hidden calibration scales & undo gauge drift, or compare two rival AWQ uploaders."""
    t0 = time.time()
    t_src = _ArchSource(target, revision=revision)
    r_src = _ArchSource(reference, revision=reference_revision)
    issues: list[str] = []
    notes: list[str] = []
    total_mb = 0.0

    # Validate formats UP FRONT (before layer discovery / INSUFFICIENT_LAYERS!) on BOTH sides!
    _reject_unsupported_non_awq_format(t_src)
    _reject_unsupported_non_awq_format(r_src)

    # Strictly require at least one genuine AutoAWQ 4-bit GEMM checkpoint!
    if not (t_src.is_awq or r_src.is_awq):
        raise ValueError(
            "awq-hf requires at least one AutoAWQ 4-bit GEMM checkpoint "
            f"(neither {target!r} nor {reference!r} is recognized as AWQ)."
        )
    if t_src.is_awq:
        _validate_supported_awq(t_src)
    if r_src.is_awq:
        _validate_supported_awq(r_src)

    # Discover input_layernorm layers present in both across ALL recognized LM wrapper aliases,
    # rejecting ambiguous duplicate aliases for the same layer deterministically!
    pat_ln = re.compile(rf"^{_LM_NORM_PREFIX_RE}layers\.(\d+)\.input_layernorm\.weight$")
    t_lns: dict[int, str] = {}
    r_lns: dict[int, str] = {}
    for k in t_src.tensor_names:
        m = pat_ln.match(k)
        if m:
            _assign_unique_layer_key(t_lns, int(m.group(1)), k, "input_layernorm", t_src.target)
    for k in r_src.tensor_names:
        m = pat_ln.match(k)
        if m:
            _assign_unique_layer_key(r_lns, int(m.group(1)), k, "input_layernorm", r_src.target)
    common_ls = sorted(set(t_lns) & set(r_lns))
    sample_ls = _select_sample_layers(common_ls, layers, n_default=3)

    if not sample_ls:
        return AwqAuditReport(
            target=target,
            reference=reference,
            mode="awq_vs_awq" if (t_src.is_awq and r_src.is_awq) else "awq_vs_float",
            verdict="INSUFFICIENT_LAYERS",
            issue_tags=issues,
            notes=["No shared input_layernorm layers found between target and reference."],
            target_commit=t_src.resolved_commit,
            reference_commit=r_src.resolved_commit,
            elapsed_sec=round(time.time() - t0, 2),
        )

    # Validate packed AWQ triplet headers on every sampled layer (catches malformed F32/bad-shape layers in rival mode too!)
    if t_src.is_awq:
        _validate_awq_sampled_layer_headers(t_src, t_lns, sample_ls)
    if r_src.is_awq:
        _validate_awq_sampled_layer_headers(r_src, r_lns, sample_ls)

    # Mode 2: Rival AWQ vs AWQ calibration fingerprint comparison (~21–47 KB total!)
    if t_src.is_awq and r_src.is_awq:
        pair_recs: list[AwqPairLayerRecord] = []
        ratio_stds: list[float] = []
        rel_diffs: list[float] = []
        min_cos = 1.0
        any_flip_or_zero = False
        min_valid_frac = 1.0
        for L in sample_ls:
            t_map, mb1 = t_src.load_tensors([t_lns[L]], preserve_f64=True)
            r_map, mb2 = r_src.load_tensors([r_lns[L]], preserve_f64=True)
            total_mb += mb1 + mb2
            g_a = t_map[t_lns[L]].double().reshape(-1)
            g_b = r_map[r_lns[L]].double().reshape(-1)
            if not (bool(torch.isfinite(g_a).all().item()) and bool(torch.isfinite(g_b).all().item())):
                if "NON_FINITE_WEIGHTS" not in issues:
                    issues.append("NON_FINITE_WEIGHTS")
                continue
            if g_a.shape != g_b.shape or g_a.numel() == 0:
                issues.append(f"SHAPE_MISMATCH(L{L}_input_layernorm({list(g_a.shape)} vs {list(g_b.shape)}))")
                continue
            a_np = g_a.numpy()
            b_np = g_b.numpy()
            a_nz = np.abs(a_np) > 1e-4
            b_nz = np.abs(b_np) > 1e-4
            valid = a_nz & b_nz
            # Catch BOTH exact one-sided zeros (even F64 1e-50 vs 0.0!) and depleted channels (>1e-4 vs <=1e-4)
            n_one_sided = int((((a_np == 0.0) ^ (b_np == 0.0)) | (a_nz ^ b_nz)).sum())
            ratios = b_np[valid] / a_np[valid]
            pos = ratios > 0
            # Detect opposite-sign norm channels using signbit (immune to float64 product underflow/overflow!)
            nonzero_both = (a_np != 0.0) & (b_np != 0.0)
            n_flipped = int((np.signbit(a_np) != np.signbit(b_np))[nonzero_both].sum())
            vfrac = float(pos.sum()) / float(len(a_np))
            min_valid_frac = min(min_valid_frac, vfrac)
            if n_flipped > 0 or n_one_sided > 0:
                any_flip_or_zero = True

            log_std = float(np.std(np.log(ratios[pos]))) if int(pos.sum()) >= 8 else None
            # Measure max relative diff across ALL channels (not just surviving valid ones!)
            all_nz = np.concatenate([np.abs(a_np[a_nz]), np.abs(b_np[b_nz])]) if (a_nz.any() or b_nz.any()) else np.array([1.0])
            scale_ref = float(np.median(all_nz))
            rel_max = float(np.max(np.abs(a_np - b_np)) / max(scale_ref, 1e-8))
            cos = float(np.dot(a_np, b_np) / (np.linalg.norm(a_np) * np.linalg.norm(b_np) + 1e-18))
            min_cos = min(min_cos, cos)
            if log_std is not None:
                ratio_stds.append(log_std)
            rel_diffs.append(rel_max)
            pair_recs.append(
                AwqPairLayerRecord(
                    layer=L,
                    n_valid_channels=int(pos.sum()),
                    n_total_channels=int(len(a_np)),
                    n_sign_flipped_channels=n_flipped,
                    n_one_sided_zero_channels=n_one_sided,
                    log_ratio_std=_safe_float(log_std, 5),
                    rel_max_diff=_safe_float(rel_max, 5),
                    norm_cosine=_safe_float(cos, 6),
                )
            )
        mean_lstd = float(np.mean(ratio_stds)) if ratio_stds else None
        max_rd = float(np.max(rel_diffs)) if rel_diffs else None
        if "NON_FINITE_WEIGHTS" in issues:
            verdict = "NON_FINITE_WEIGHTS"
        elif any(t.startswith("SHAPE_MISMATCH") for t in issues):
            verdict = "SHAPE_MISMATCH"
        elif not pair_recs:
            verdict = "INSUFFICIENT_LAYERS"
        elif (
            not any_flip_or_zero
            and min_valid_frac >= 0.95
            and min_cos >= 0.999
            and mean_lstd is not None
            and mean_lstd <= 0.002
            and max_rd is not None
            and max_rd <= 0.01
        ):
            verdict = "IDENTICAL_CALIBRATION_SCALES"
            notes.append("Input-layernorm calibration scales match to <=1% max relative diff (likely identical quantization run or repack).")
        elif (
            not any_flip_or_zero
            and min_valid_frac >= 0.90
            and min_cos >= 0.98
            and mean_lstd is not None
            and mean_lstd <= 0.05
        ):
            verdict = "SIMILAR_CALIBRATION_DISTRIBUTION"
            notes.append("Calibration scale profiles closely track each other (similar calibration dataset/recipe).")
        else:
            verdict = "DIVERGENT_CALIBRATION_SCALES"
            notes.append("Substantially different AWQ calibration scales (distinct calibration corpus, quantizer, zeroed/flipped channels, or base weights).")
        return AwqAuditReport(
            target=target,
            reference=reference,
            mode="awq_vs_awq",
            verdict=verdict,
            pair_layers=pair_recs,
            mean_log_ratio_std=_safe_float(mean_lstd, 5),
            issue_tags=issues,
            notes=notes,
            target_commit=t_src.resolved_commit,
            reference_commit=r_src.resolved_commit,
            coverage={"layers_sampled": sample_ls, "streamed_mb": round(total_mb, 4)},
            elapsed_sec=round(time.time() - t0, 2),
        )

    # Mode 1: AWQ vs floating-point parent (orient cleanly even if caller passed float target --vs AWQ ref)
    awq_side = "target"
    awq_src, flt_src = t_src, r_src
    awq_lns, flt_lns = t_lns, r_lns
    if r_src.is_awq and not t_src.is_awq:
        awq_side = "reference"
        awq_src, flt_src = r_src, t_src
        awq_lns, flt_lns = r_lns, t_lns

    # Note stale AWQ config on a non-AWQ floating-point comparison checkpoint (non-AWQ methods were already rejected above)
    flt_qcfg = flt_src.config.get("quantization_config")
    if isinstance(flt_qcfg, dict) and str(flt_qcfg.get("quant_method") or "").strip().lower() == "awq":
        notes.append(
            f"Non-AWQ checkpoint {flt_src.target} declares quantization_config.quant_method='awq' "
            "but contains no packed AWQ triplets; evaluated as a floating-point checkpoint."
        )

    imat_data: dict[str, np.ndarray] | None = None
    imat_commit: str | None = None
    if imatrix is not None:
        im_p = Path(imatrix)
        if im_p.is_file():
            raw_im = im_p.read_bytes()
        else:
            raw_im, imat_commit = _remote._http_get_with_commit(imatrix, timeout=60)
        total_mb += len(raw_im) / (1024 * 1024)
        imat_data = parse_imatrix_bytes(raw_im)

    layer_recs: list[AwqLayerRecord] = []
    all_rs: list[float] = []
    all_reds: list[float] = []
    all_undone: list[float] = []
    all_shat_stds: list[float] = []
    max_dev_from_1_all = 0.0
    any_sign_contradiction = False
    any_missing_proj = False
    any_scaled_layer_mismatch = False

    for L in sample_ls:
        t_ln_map, mb1 = awq_src.load_tensors([awq_lns[L]], preserve_f64=True)
        r_ln_map, mb2 = flt_src.load_tensors([flt_lns[L]], preserve_f64=True)
        total_mb += mb1 + mb2
        awq_ln = t_ln_map[awq_lns[L]].double().reshape(-1)
        ref_ln = r_ln_map[flt_lns[L]].double().reshape(-1)

        if not (bool(torch.isfinite(awq_ln).all().item()) and bool(torch.isfinite(ref_ln).all().item())):
            if "NON_FINITE_WEIGHTS" not in issues:
                issues.append("NON_FINITE_WEIGHTS")
            continue
        if awq_ln.shape != ref_ln.shape or awq_ln.numel() == 0:
            issues.append(f"SHAPE_MISMATCH(L{L}_input_layernorm({list(awq_ln.shape)} vs {list(ref_ln.shape)}))")
            continue

        # Sign-preserving norm ratio in full float64 (preserving tiny F64 norms like 1e-50 without F32 underflow!):
        # ANY opposite-sign non-zero channel or one-sided exact-zero channel contradicts positive AWQ diagonal scaling.
        ref_np = ref_ln.numpy()
        awq_np = awq_ln.numpy()
        valid = (np.abs(awq_np) > 1e-4) & (np.abs(ref_np) > 1e-4)
        s_hat = np.ones_like(ref_np)
        s_hat[valid] = ref_np[valid] / awq_np[valid]
        valid_pos = valid & (s_hat > 0)
        nonzero_both = (awq_np != 0.0) & (ref_np != 0.0)
        n_flipped = int((np.signbit(awq_np) != np.signbit(ref_np))[nonzero_both].sum())
        n_one_sided_zero = int(((awq_np == 0.0) ^ (ref_np == 0.0)).sum())
        n_pos = int(valid_pos.sum())

        if n_flipped > 0 or n_one_sided_zero > 0 or n_pos < int(0.8 * len(ref_np)):
            any_sign_contradiction = True

        s_hat_safe = np.where(valid_pos, s_hat, 1.0)
        shat_std = float(s_hat[valid_pos].std()) if n_pos >= 2 else 0.0
        layer_max_dev_from_1 = float(np.max(np.abs(s_hat[valid_pos] - 1.0))) if n_pos > 0 else 0.0
        max_dev_from_1_all = max(max_dev_from_1_all, layer_max_dev_from_1)
        if n_pos >= 8:
            all_shat_stds.append(shat_std)

        r_log_im: float | None = None
        r_lin_im: float | None = None
        if imat_data is not None and f"blk.{L}.attn_q.weight" in imat_data and n_pos >= 8:
            im_v = imat_data[f"blk.{L}.attn_q.weight"].astype(np.float64)
            if len(im_v) == len(s_hat):
                im_rms = np.sqrt(np.maximum(im_v, 1e-18))
                r_log_im = _pearson(np.log(s_hat[valid_pos]), np.log(im_rms[valid_pos]))
                r_lin_im = _pearson(s_hat[valid_pos], im_rms[valid_pos])

        prefix_l = awq_lns[L].rsplit(".input_layernorm.weight", 1)[0]
        ref_prefix_l = flt_lns[L].rsplit(".input_layernorm.weight", 1)[0]

        proj_recs: list[AwqProjRecord] = []
        missing_projs: list[str] = []
        s_hat_t = torch.from_numpy(s_hat_safe).unsqueeze(0)
        for proj in ("q_proj", "k_proj", "v_proj"):
            flt_sfx = f"layers.{L}.self_attn.{proj}.weight"
            flt_matches = [
                k for k in flt_src.tensor_names
                if (k == flt_sfx or k.endswith("." + flt_sfx))
                and not any(tok in k.lower() for tok in ("vision_tower", "vision_model", "visual.", "audio_tower", "audio_model"))
            ]
            if len(flt_matches) > 1:
                raise ValueError(
                    f"Ambiguous duplicate projection aliases for layer {L} {proj} in {flt_src.target}: {sorted(flt_matches)}"
                )
            t_key = f"{prefix_l}.self_attn.{proj}.weight"
            r_key = f"{ref_prefix_l}.self_attn.{proj}.weight"
            t_pmap, pmb1 = awq_src.load_tensors([t_key])
            r_pmap, pmb2 = flt_src.load_tensors([r_key])
            total_mb += pmb1 + pmb2
            if t_key not in t_pmap or r_key not in r_pmap:
                missing_projs.append(proj)
                any_missing_proj = True
                continue
            W_t = t_pmap[t_key].double()
            W_r = r_pmap[r_key].double()
            if not (bool(torch.isfinite(W_t).all().item()) and bool(torch.isfinite(W_r).all().item())):
                if "NON_FINITE_WEIGHTS" not in issues:
                    issues.append("NON_FINITE_WEIGHTS")
                del W_t, W_r
                continue
            if (
                W_t.ndim != 2
                or W_r.ndim != 2
                or W_t.numel() == 0
                or W_r.numel() == 0
                or W_t.shape != W_r.shape
                or int(W_t.shape[1]) != len(s_hat)
            ):
                issues.append(f"SHAPE_MISMATCH(L{L}_{proj}({list(W_t.shape)} vs {list(W_r.shape)}))")
                del W_t, W_r
                continue

            num = (W_t * W_r).sum(dim=0)
            den = W_r.pow(2).sum(dim=0).clamp(min=1e-12)
            s_tilde = (num / den).numpy()

            r_norm = float(W_r.norm().item())
            raw_rel = float((W_t - W_r).norm().item() / max(r_norm, 1e-12)) * 100.0
            W_undone = W_t / s_hat_t
            undone_rel = float((W_undone - W_r).norm().item() / max(r_norm, 1e-12)) * 100.0
            red_x = raw_rel / max(undone_rel, 1e-6)

            # Only compute/aggregate Pearson correlation on layers with meaningful scale variance (shat_std >= 1e-4);
            # near-constant layers (e.g. 1.25 ± 5e-5) have noise-dominated correlations and are verified by drift reduction.
            r_lin = _pearson(s_hat[valid_pos], s_tilde[valid_pos]) if (n_pos >= 8 and shat_std >= 1e-4) else None
            vp2 = valid_pos & (s_tilde > 0)
            r_log = _pearson(np.log(s_hat[vp2]), np.log(s_tilde[vp2])) if (int(vp2.sum()) >= 8 and shat_std >= 1e-4) else None

            if r_lin is not None:
                all_rs.append(r_lin)
            all_reds.append(red_x)
            all_undone.append(undone_rel)
            # When non-trivial norm scaling is present on this layer — whether varying (shat_std >= 1e-4)
            # OR materially non-identity constant scaling (e.g. uniform s_hat = 1.25) — undoing s_hat MUST
            # strictly improve projection drift (never worsen it!), and varying scaling requires r >= 0.70!
            if shat_std >= 1e-4:
                if r_lin is None or r_lin < 0.70 or undone_rel >= raw_rel or undone_rel > 35.0:
                    any_scaled_layer_mismatch = True
            elif layer_max_dev_from_1 >= 0.01:
                if undone_rel >= raw_rel or undone_rel > 35.0:
                    any_scaled_layer_mismatch = True

            proj_recs.append(
                AwqProjRecord(
                    projection=proj,
                    r_shat_vs_stilde=_safe_float(r_lin, 4),
                    r_log_shat_vs_stilde=_safe_float(r_log, 4),
                    raw_rel_diff_pct=round(raw_rel, 2),
                    undone_rel_diff_pct=round(undone_rel, 2),
                    drift_reduction_x=round(red_x, 2),
                )
            )
            del W_t, W_r, W_undone

        layer_recs.append(
            AwqLayerRecord(
                layer=L,
                n_valid_channels=n_pos,
                n_total_channels=int(len(ref_np)),
                n_sign_flipped_channels=n_flipped,
                s_hat_min=round(float(s_hat[valid_pos].min()), 4) if n_pos > 0 else None,
                s_hat_median=round(float(np.median(s_hat[valid_pos])), 4) if n_pos > 0 else None,
                s_hat_max=round(float(s_hat[valid_pos].max()), 4) if n_pos > 0 else None,
                s_hat_std=round(shat_std, 4) if n_pos >= 2 else None,
                r_log_shat_vs_imatrix_rms=_safe_float(r_log_im, 4),
                r_shat_vs_imatrix_rms=_safe_float(r_lin_im, 4),
                projections=proj_recs,
                missing_projections=missing_projs,
            )
        )

    mean_r = float(np.mean(all_rs)) if all_rs else None
    mean_red = float(np.mean(all_reds)) if all_reds else None
    med_std = float(np.median(all_shat_stds)) if all_shat_stds else 0.0
    max_undone = float(np.max(all_undone)) if all_undone else 0.0

    if "NON_FINITE_WEIGHTS" in issues:
        verdict = "NON_FINITE_WEIGHTS"
    elif any(t.startswith("SHAPE_MISMATCH") for t in issues):
        verdict = "SHAPE_MISMATCH"
    elif any_sign_contradiction:
        verdict = "AWQ_GAUGE_MISMATCH_OR_EDITED"
        issues.append("AWQ_GAUGE_MISMATCH_OR_EDITED")
        notes.append(
            "Sign-inverted or depleted input_layernorm ratios detected (AWQ diagonal scales must be strictly positive)."
        )
    elif not layer_recs:
        verdict = "INSUFFICIENT_LAYERS"
    elif all_undone and (
        max_undone > 35.0
        or any_scaled_layer_mismatch
        or (med_std >= 1e-4 and (mean_r is None or mean_r < 0.70 or mean_red is None or mean_red <= 1.0))
    ):
        verdict = "AWQ_GAUGE_MISMATCH_OR_EDITED"
        issues.append("AWQ_GAUGE_MISMATCH_OR_EDITED")
        notes.append(
            f"Recovered norm scales do not cleanly invert linear projections (mean r={_safe_float(mean_r)}, "
            f"mean drift reduction={_safe_float(mean_red, 2)}x, max undone drift={round(max_undone, 2)}%): "
            "indicates post-quantization edits, mismatched parent checkpoint, or non-standard scaling."
        )
    elif any_missing_proj:
        verdict = "INCOMPLETE_AWQ_PROJECTIONS"
        issues.append("INCOMPLETE_AWQ_PROJECTIONS")
        notes.append("One or more expected attention projections (q_proj/k_proj/v_proj) were missing on sampled layer(s).")
    elif not all_undone:
        verdict = "INSUFFICIENT_LAYERS"
    elif med_std < 1e-4 and max_dev_from_1_all < 0.01:
        verdict = "NO_AWQ_GAUGE_SCALING"
        notes.append("input_layernorm ratios are flat near 1.0 (std < 1e-4) with low projection drift; no AWQ diagonal scaling folded into norms.")
    else:
        verdict = "AWQ_GAUGE_VERIFIED"
        notes.append(
            f"Recovered AWQ diagonal scales match held-out Q/K/V columns (mean r={_safe_float(mean_r)}) and reduce apparent drift by {_safe_float(mean_red, 2)}x."
        )

    return AwqAuditReport(
        target=target,
        reference=reference,
        mode="awq_vs_float",
        verdict=verdict,
        layers=layer_recs,
        mean_scale_r=_safe_float(mean_r, 4),
        mean_drift_reduction_x=_safe_float(mean_red, 2),
        issue_tags=issues,
        notes=notes,
        target_commit=t_src.resolved_commit,
        reference_commit=r_src.resolved_commit,
        imatrix_commit=imat_commit,
        coverage={
            "layers_sampled": sample_ls,
            "awq_side": awq_side,
            "target_is_awq": t_src.is_awq,
            "reference_is_awq": r_src.is_awq,
            "imatrix_loaded": imat_data is not None,
            "streamed_mb": round(total_mb, 3),
        },
        elapsed_sec=round(time.time() - t0, 2),
    )


# ---------------------------------------------------------------------------
# 4. DEAD-ROW ATTENUATION CHRONOMETER (chronometer_hf)
# ---------------------------------------------------------------------------

@dataclass
class ChronometerReport:
    target: str
    parent: str
    verdict: str
    row_offset: int
    rows_sampled: int
    n_zero_padded_rows: int
    n_exact_bit_identical_rows: int
    n_attenuated_candidate_rows: int
    median_row_cos: float | None
    max_row_cos: float | None
    g_fit: float | None
    g_rel_iqr_pct: float | None
    g_rel_std_pct: float | None
    decay_integral: float | None  # -ln(g_fit) ≈ λ · Σ η_t under decoupled AdamW (0 < g < 1)
    heldout_0ulp_pct: float | None
    heldout_le1ulp_pct: float | None
    heldout_le2ulp_pct: float | None
    unscaled_parent_0ulp_pct: float | None
    heldout_rel_residual_pct: float | None
    tied_embeddings_declared: bool
    issue_tags: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    target_commit: str | None = None
    parent_commit: str | None = None
    coverage: dict[str, Any] = field(default_factory=dict)
    elapsed_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _bf16_ulp_dist(a_f32: torch.Tensor, b_f32: torch.Tensor) -> torch.Tensor:
    ua = a_f32.to(torch.bfloat16).view(torch.uint16).to(torch.int32)
    ub = b_f32.to(torch.bfloat16).view(torch.uint16).to(torch.int32)
    oa = torch.where((ua & 0x8000) != 0, 0x8000 - (ua & 0x7FFF), ua + 0x8000)
    ob = torch.where((ub & 0x8000) != 0, 0x8000 - (ub & 0x7FFF), ub + 0x8000)
    return (oa - ob).abs()


_LOSSLESS_NATIVE_FLOAT_DTYPES = frozenset({
    "BF16",
    "F16",
    "F32",
    "F64",
    "torch.bfloat16",
    "torch.float16",
    "torch.float32",
    "torch.float64",
})


def analyze_dead_row_chronometer(
    target_rows: torch.Tensor,
    parent_rows: torch.Tensor,
    *,
    target_name: str = "target",
    parent_name: str = "parent",
    row_offset: int = 0,
    tied_embeddings_declared: bool = False,
    target_dtype: str | None = None,
    parent_dtype: str | None = None,
    is_dequantized: bool = False,
) -> ChronometerReport:
    """Fit and held-out-verify scalar AdamW weight-decay fossils on tail embedding rows."""
    t_dt = target_dtype if target_dtype is not None else str(target_rows.dtype)
    p_dt = parent_dtype if parent_dtype is not None else str(parent_rows.dtype)
    same_native_dtype = (t_dt == p_dt)
    is_lossless_native_pair = (
        same_native_dtype
        and (t_dt in _LOSSLESS_NATIVE_FLOAT_DTYPES)
        and not is_dequantized
    )
    A = target_rows.detach().cpu().double()
    B = parent_rows.detach().cpu().double()
    issues: list[str] = []
    notes: list[str] = []

    if A.shape != B.shape or A.ndim != 2 or A.shape[0] == 0 or A.shape[1] == 0:
        issues.append(f"SHAPE_MISMATCH(embed_rows({list(A.shape)} vs {list(B.shape)}))")
        return ChronometerReport(
            target=target_name,
            parent=parent_name,
            verdict="SHAPE_MISMATCH",
            row_offset=row_offset,
            rows_sampled=int(A.shape[0]) if A.ndim >= 1 else 0,
            n_zero_padded_rows=0,
            n_exact_bit_identical_rows=0,
            n_attenuated_candidate_rows=0,
            median_row_cos=None,
            max_row_cos=None,
            g_fit=None,
            g_rel_iqr_pct=None,
            g_rel_std_pct=None,
            decay_integral=None,
            heldout_0ulp_pct=None,
            heldout_le1ulp_pct=None,
            heldout_le2ulp_pct=None,
            unscaled_parent_0ulp_pct=None,
            heldout_rel_residual_pct=None,
            tied_embeddings_declared=tied_embeddings_declared,
            issue_tags=issues,
        )

    if not (bool(torch.isfinite(A).all().item()) and bool(torch.isfinite(B).all().item())):
        issues.append("NON_FINITE_WEIGHTS")
        return ChronometerReport(
            target=target_name,
            parent=parent_name,
            verdict="NON_FINITE_WEIGHTS",
            row_offset=row_offset,
            rows_sampled=int(A.shape[0]),
            n_zero_padded_rows=0,
            n_exact_bit_identical_rows=0,
            n_attenuated_candidate_rows=0,
            median_row_cos=None,
            max_row_cos=None,
            g_fit=None,
            g_rel_iqr_pct=None,
            g_rel_std_pct=None,
            decay_integral=None,
            heldout_0ulp_pct=None,
            heldout_le1ulp_pct=None,
            heldout_le2ulp_pct=None,
            unscaled_parent_0ulp_pct=None,
            heldout_rel_residual_pct=None,
            tied_embeddings_declared=tied_embeddings_declared,
            issue_tags=issues,
        )

    # Exact zero-padding detection (does NOT misclassify subnormal non-zero rows as zero padding!)
    is_zero_padded = (A == 0.0).all(dim=1) | (B == 0.0).all(dim=1)
    n_zero = int(is_zero_padded.sum().item())
    nz = ~is_zero_padded

    if int(nz.sum().item()) == 0:
        notes.append("All sampled tail embedding rows are exact-zero padded; try an earlier --row-offset.")
        return ChronometerReport(
            target=target_name,
            parent=parent_name,
            verdict="NO_SHARED_DEAD_ROW_FOSSIL",
            row_offset=row_offset,
            rows_sampled=int(A.shape[0]),
            n_zero_padded_rows=n_zero,
            n_exact_bit_identical_rows=0,
            n_attenuated_candidate_rows=0,
            median_row_cos=None,
            max_row_cos=None,
            g_fit=None,
            g_rel_iqr_pct=None,
            g_rel_std_pct=None,
            decay_integral=None,
            heldout_0ulp_pct=None,
            heldout_le1ulp_pct=None,
            heldout_le2ulp_pct=None,
            unscaled_parent_0ulp_pct=None,
            heldout_rel_residual_pct=None,
            tied_embeddings_declared=tied_embeddings_declared,
            notes=notes,
        )

    An, Bn = A[nz], B[nz]

    # Exact native bit-equality requires BOTH identical lossless native floating storage dtype (BF16/F16/F32/F64,
    # never dequantized packed MLX U32 where distinct packed bits + compensating scales decode identically!) AND
    # identical float64 value+signbit (distinguishing F64 ULP diffs and +0.0 vs -0.0).
    val_eq = ((An == Bn) & (torch.signbit(An) == torch.signbit(Bn))).all(dim=1)
    n_val_eq = int(val_eq.sum().item())
    bit_eq = val_eq if is_lossless_native_pair else torch.zeros_like(val_eq)
    n_exact = int(bit_eq.sum().item())

    na_n = An.norm(dim=1)
    nb_n = Bn.norm(dim=1)
    valid_norm = (na_n > 1e-12) & (nb_n > 1e-12)
    rcos = torch.zeros(int(An.shape[0]), dtype=torch.float64)
    if bool(valid_norm.any().item()):
        rcos[valid_norm] = (An[valid_norm] * Bn[valid_norm]).sum(dim=1) / (na_n[valid_norm] * nb_n[valid_norm])
    cand_idx = torch.where(valid_norm & (rcos > 0.9999) & (~bit_eq))[0]
    n_cand = int(cand_idx.numel())

    med_cos = round(float(rcos[valid_norm].median().item()), 6) if bool(valid_norm.any().item()) else None
    max_cos = round(float(rcos[valid_norm].max().item()), 6) if bool(valid_norm.any().item()) else None

    g_fit: float | None = None
    g_rel_iqr: float | None = None
    g_rel_std: float | None = None
    decay_int: float | None = None
    h0: float | None = None
    h1: float | None = None
    h2: float | None = None
    b0: float | None = None
    h_res: float | None = None

    if n_cand >= 6:
        half = n_cand // 2
        fit_i, hold_i = cand_idx[:half], cand_idx[half:]
        A_fit, B_fit = An[fit_i], Bn[fit_i]
        A_hold, B_hold = An[hold_i], Bn[hold_i]

        # Exact unbiased float64 least-squares ratio (no additive denominator epsilon that biases tiny norms!)
        b2_row = Bn[cand_idx].pow(2).sum(dim=1)
        g_per_row = ((An[cand_idx] * Bn[cand_idx]).sum(dim=1) / b2_row).numpy()
        g_med = float(np.median(g_per_row))
        g_iqr = float(np.percentile(g_per_row, 75) - np.percentile(g_per_row, 25))
        g_std = float(np.std(g_per_row))

        b2_fit = float(B_fit.pow(2).sum().item())
        g_fit_raw = float((A_fit * B_fit).sum().item() / b2_fit) if b2_fit > 0.0 else 0.0
        g_fit = round(g_fit_raw, 8)
        g_rel_iqr = round(100.0 * g_iqr / abs(g_med), 4) if abs(g_med) > 0.0 else 0.0
        g_rel_std = round(100.0 * g_std / abs(g_med), 4) if abs(g_med) > 0.0 else 0.0
        if 0.0 < g_fit < 1.0:
            decay_int = round(-math.log(g_fit_raw), 6)

        pred = (g_fit_raw * B_hold).to(torch.bfloat16)
        actual = A_hold.to(torch.bfloat16)
        ulps = _bf16_ulp_dist(pred.float(), actual.float())
        h0 = round(100.0 * float((ulps == 0).float().mean().item()), 2)
        h1 = round(100.0 * float((ulps <= 1).float().mean().item()), 2)
        h2 = round(100.0 * float((ulps <= 2).float().mean().item()), 2)
        ulps_base = _bf16_ulp_dist(B_hold.float(), actual.float())
        b0 = round(100.0 * float((ulps_base == 0).float().mean().item()), 2)
        a_hold_norm = float(A_hold.norm().item())
        h_res = round(100.0 * float((A_hold - g_fit_raw * B_hold).norm().item() / a_hold_norm), 4) if a_hold_norm > 0.0 else 0.0

    if tied_embeddings_declared:
        notes.append("Config declares tie_word_embeddings=true; tied lm_head receives negative gradients on unused tokens, reducing pure dead-row survival.")
    if not is_lossless_native_pair and n_val_eq > 0:
        if is_dequantized or t_dt not in _LOSSLESS_NATIVE_FLOAT_DTYPES or p_dt not in _LOSSLESS_NATIVE_FLOAT_DTYPES:
            notes.append(
                f"Embeddings are stored in quantized/non-lossless representation ({t_dt} vs {p_dt}); "
                f"{n_val_eq} rows match numerically after decoding (g=1.0) rather than verified native bit-identity."
            )
        else:
            notes.append(
                f"Native embedding dtypes differ ({t_dt} vs {p_dt}); {n_val_eq} rows are numerically equal "
                "(g=1.0 after dtype conversion) rather than bit-identical."
            )

    if n_exact >= 10 and n_exact >= n_cand:
        verdict = "SHARED_INIT_EXACT_FROZEN_ROWS"
        notes.append(
            f"{n_exact} non-zero tail embedding rows are bit-identical in native {t_dt} "
            "(shared init with zero/negligible embedding weight decay)."
        )
    elif (
        n_cand >= 10
        and g_fit is not None
        and 0.0 < g_fit < 1.0
        and g_rel_iqr is not None
        and g_rel_iqr <= 0.5
        and h2 is not None
        and h2 >= 60.0
    ):
        verdict = "SHARED_INIT_SCALAR_DECAY_CONFIRMED"
        notes.append(
            f"{n_cand} inactive rows follow a single scalar attenuation g={g_fit:.6f} (rel IQR={g_rel_iqr:.4f}%, held-out <=2-ULP={h2:.1f}%). "
            "Decay integral -ln(g) reflects the product λ·Ση_t (λ and Ση_t are not separately identifiable)."
        )
    elif (
        n_cand >= 10
        and g_fit is not None
        and g_fit >= 1.0
        and g_rel_iqr is not None
        and g_rel_iqr <= 0.5
        and h2 is not None
        and h2 >= 60.0
    ):
        verdict = "SHARED_INIT_SCALAR_SCALED"
        notes.append(
            f"{n_cand} inactive rows follow a uniform non-decaying scalar multiplier g={g_fit:.6f} (rel IQR={g_rel_iqr:.4f}%, held-out <=2-ULP={h2:.1f}%), "
            "consistent with uniform weight rescaling or BF16-rounded minor drift rather than AdamW attenuation."
        )
    elif n_exact + n_cand >= 5:
        verdict = "SHARED_INIT_PARTIAL_FOSSIL"
    else:
        verdict = "NO_SHARED_DEAD_ROW_FOSSIL"

    return ChronometerReport(
        target=target_name,
        parent=parent_name,
        verdict=verdict,
        row_offset=row_offset,
        rows_sampled=int(A.shape[0]),
        n_zero_padded_rows=n_zero,
        n_exact_bit_identical_rows=n_exact,
        n_attenuated_candidate_rows=n_cand,
        median_row_cos=med_cos,
        max_row_cos=max_cos,
        g_fit=g_fit,
        g_rel_iqr_pct=g_rel_iqr,
        g_rel_std_pct=g_rel_std,
        decay_integral=decay_int,
        heldout_0ulp_pct=h0,
        heldout_le1ulp_pct=h1,
        heldout_le2ulp_pct=h2,
        unscaled_parent_0ulp_pct=b0,
        heldout_rel_residual_pct=h_res,
        tied_embeddings_declared=tied_embeddings_declared,
        issue_tags=issues,
        notes=notes,
    )


def chronometer_hf(
    target: str,
    parent: str,
    *,
    tail_rows: int = 1500,
    row_offset: int | None = None,
    embed_key: str = "model.embed_tokens.weight",
    revision: str = "main",
    parent_revision: str = "main",
) -> ChronometerReport:
    """Run Dead-Row Attenuation Chronometry between target and parent embeddings."""
    t0 = time.time()
    t_src = _ArchSource(target, revision=revision)
    p_src = _ArchSource(parent, revision=parent_revision)

    if t_src.kind in ("hf_gguf", "local_gguf") or p_src.kind in ("hf_gguf", "local_gguf"):
        raise ValueError(
            "chronometer-hf requires safetensors checkpoints (GGUF embedding row slicing is not supported)."
        )

    t_meta = t_src.get_tensor_meta(embed_key)
    p_meta = p_src.get_tensor_meta(embed_key)
    t_dtype = t_meta[0] if t_meta is not None else None
    p_dtype = p_meta[0] if p_meta is not None else None
    t_shape = t_meta[1] if t_meta is not None else t_src.get_shape(embed_key)
    p_shape = p_meta[1] if p_meta is not None else p_src.get_shape(embed_key)
    tied = bool(t_src.config.get("tie_word_embeddings", False) or p_src.config.get("tie_word_embeddings", False))

    if t_shape is None or p_shape is None or len(t_shape) != 2 or len(p_shape) != 2:
        return ChronometerReport(
            target=target,
            parent=parent,
            verdict="INSUFFICIENT_TENSORS",
            row_offset=row_offset or 0,
            rows_sampled=0,
            n_zero_padded_rows=0,
            n_exact_bit_identical_rows=0,
            n_attenuated_candidate_rows=0,
            median_row_cos=None,
            max_row_cos=None,
            g_fit=None,
            g_rel_iqr_pct=None,
            g_rel_std_pct=None,
            decay_integral=None,
            heldout_0ulp_pct=None,
            heldout_le1ulp_pct=None,
            heldout_le2ulp_pct=None,
            unscaled_parent_0ulp_pct=None,
            heldout_rel_residual_pct=None,
            tied_embeddings_declared=tied,
            notes=[f"Could not locate 2D embedding tensor {embed_key!r} in both checkpoints."],
            target_commit=t_src.resolved_commit,
            parent_commit=p_src.resolved_commit,
            elapsed_sec=round(time.time() - t0, 2),
        )

    if t_shape[1] != p_shape[1]:
        return ChronometerReport(
            target=target,
            parent=parent,
            verdict="SHAPE_MISMATCH",
            row_offset=row_offset or 0,
            rows_sampled=0,
            n_zero_padded_rows=0,
            n_exact_bit_identical_rows=0,
            n_attenuated_candidate_rows=0,
            median_row_cos=None,
            max_row_cos=None,
            g_fit=None,
            g_rel_iqr_pct=None,
            g_rel_std_pct=None,
            decay_integral=None,
            heldout_0ulp_pct=None,
            heldout_le1ulp_pct=None,
            heldout_le2ulp_pct=None,
            unscaled_parent_0ulp_pct=None,
            heldout_rel_residual_pct=None,
            tied_embeddings_declared=tied,
            issue_tags=[f"SHAPE_MISMATCH({embed_key}({t_shape} vs {p_shape}))"],
            target_commit=t_src.resolved_commit,
            parent_commit=p_src.resolved_commit,
            elapsed_sec=round(time.time() - t0, 2),
        )

    shared_vocab = min(int(t_shape[0]), int(p_shape[0]))
    if row_offset is None:
        eff_offset = max(0, shared_vocab - int(tail_rows))
        take = min(int(tail_rows), shared_vocab - eff_offset)
    else:
        eff_offset = max(0, int(row_offset))
        take = max(0, min(int(tail_rows), shared_vocab - eff_offset))

    t_rows, mb_t = t_src.load_embed_rows(embed_key, take, row_offset=eff_offset, preserve_f64=True)
    p_rows, mb_p = p_src.load_embed_rows(embed_key, take, row_offset=eff_offset, preserve_f64=True)

    # Validate finiteness BEFORE considering auto step-back so corrupted tail rows are NEVER discarded!
    both_finite = bool(torch.isfinite(t_rows).all().item()) and bool(torch.isfinite(p_rows).all().item())
    if (
        both_finite
        and row_offset is None
        and eff_offset > 0
        and t_rows.shape[0] > 0
        and p_rows.shape[0] > 0
        and bool(((t_rows == 0.0).all(dim=1) | (p_rows == 0.0).all(dim=1)).all().item())
    ):
        eff_offset = max(0, eff_offset - int(tail_rows))
        take = max(0, min(int(tail_rows), shared_vocab - eff_offset))
        t_rows, mb_t2 = t_src.load_embed_rows(embed_key, take, row_offset=eff_offset, preserve_f64=True)
        p_rows, mb_p2 = p_src.load_embed_rows(embed_key, take, row_offset=eff_offset, preserve_f64=True)
        mb_t += mb_t2
        mb_p += mb_p2

    deq_pair = bool(t_src.is_tensor_mlx(embed_key) or p_src.is_tensor_mlx(embed_key))
    rep = analyze_dead_row_chronometer(
        t_rows,
        p_rows,
        target_name=target,
        parent_name=parent,
        row_offset=eff_offset,
        tied_embeddings_declared=tied,
        target_dtype=t_dtype,
        parent_dtype=p_dtype,
        is_dequantized=deq_pair,
    )
    if t_shape[0] != p_shape[0]:
        rep.notes.append(f"Vocab sizes differ ({t_shape[0]} vs {p_shape[0]}); compared shared tail up to id {shared_vocab - 1}.")
    rep.target_commit = t_src.resolved_commit
    rep.parent_commit = p_src.resolved_commit
    rep.elapsed_sec = round(time.time() - t0, 2)
    rep.coverage = {
        "embed_key": embed_key,
        "target_dtype": t_dtype,
        "parent_dtype": p_dtype,
        "target_vocab_shape": t_shape,
        "parent_vocab_shape": p_shape,
        "row_offset": eff_offset,
        "rows_sampled": int(t_rows.shape[0]),
        "streamed_mb": round(mb_t + mb_p, 3),
    }
    return rep
