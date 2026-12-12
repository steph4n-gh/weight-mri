"""Zero-data, zero-base-model surgical weight healing ("Brain Surgery").

Two blind healing modes:
1. ``orth`` (default, fast, zero Theta dependency):
   Detects rank-1 over-ablation spikes on residual-writing projections (``o_proj`` / ``down_proj``)
   via leading singular value spike ratio ``sigma_1 / sigma_2``. When a matrix was over-ablated
   as ``W_bad = (I - alpha * r r^T) W_clean`` with ``alpha > 1``, the leading left singular vector
   ``u_1`` aligns with ``r`` (>0.99 cosine) and blind orthogonal resection
   ``W_healed = (I - u_1 u_1^T) W_bad`` mathematically cancels ``alpha`` back to optimal
   ``alpha = 1.0`` abliteration without seeing ``W_clean`` or any data.

2. ``theta-svd``:
   Uses Theta's decoded weight estimate ``W_theta = Decode(Encode(W))`` to form the blind
   off-manifold residual ``R = W - W_theta``, then excises its top-k low-rank component
   ``W_healed = W - strength * SVD_k(R)`` (effective on over-fused low-rank LoRAs).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import time
from typing import Any
import urllib.error

import torch

from .remote import (
    SUPPORTED_GGUF_TYPES,
    fetch_gguf_tensor_remote,
    gguf_to_hf_key,
    infer_num_layers,
    open_hf_safetensors,
    open_local_safetensors,
    parse_gguf_remote,
    pick_default_gguf_file,
    stream_hf_tensors,
)

_O_PROJ_SUFFIXES = (".self_attn.o_proj.weight", ".attention.wo.weight", ".self_attn.out_proj.weight")
_DOWN_PROJ_SUFFIXES = (".mlp.down_proj.weight", ".feed_forward.w2.weight")
_NON_LLM_TOWER_TOKENS = ("vision_tower", "vision_model", "visual.", "audio_tower", "audio_model", "mm_projector")


@dataclass
class LayerHealRecord:
    key: str
    kind: str  # "o_proj" | "down_proj" | "other"
    shape: list[int]
    sigma_0: float
    sigma_1: float
    spike_ratio: float
    u0_pr: float
    threshold: float
    healed: bool
    skipped_sink: bool = False
    rel_change: float = 0.0


@dataclass
class HealReport:
    source: str
    mode: str
    dry_run: bool
    n_inspected: int
    n_healed: int
    output_path: str | None
    layers: list[LayerHealRecord] = field(default_factory=list)
    format: str = "safetensors_local"
    resolved_commit: str | None = None
    coverage: dict[str, Any] = field(default_factory=dict)
    streamed_mb: float = 0.0
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "resolved_commit": self.resolved_commit,
            "format": self.format,
            "mode": self.mode,
            "dry_run": self.dry_run,
            "n_inspected": self.n_inspected,
            "n_healed": self.n_healed,
            "n_skipped_sinks": sum(1 for r in self.layers if r.skipped_sink),
            "output_path": self.output_path,
            "coverage": self.coverage,
            "streamed_mb": round(self.streamed_mb, 2),
            "elapsed_s": round(self.elapsed_s, 2),
            "layers": [
                {
                    "key": r.key,
                    "kind": r.kind,
                    "shape": r.shape,
                    "sigma_0": round(r.sigma_0, 4),
                    "sigma_1": round(r.sigma_1, 4),
                    "spike_ratio": round(r.spike_ratio, 4),
                    "u0_pr": round(r.u0_pr, 4),
                    "threshold": round(r.threshold, 3),
                    "healed": r.healed,
                    "skipped_sink": r.skipped_sink,
                    "rel_change_pct": round(r.rel_change * 100.0, 2),
                }
                for r in self.layers
            ],
        }


def _extract_layer_indices(keys: list[str]) -> list[int]:
    pat = re.compile(r"(?:^|\.)(?:layers|blk|h)\.(\d+)\.")
    return sorted({int(m.group(1)) for k in keys if (m := pat.search(k))})


def _build_heal_coverage(
    records: list[LayerHealRecord],
    *,
    total_layers: int,
    include_down_proj: bool,
    streamed_mb: float,
    requested_layers: list[int] | None = None,
) -> dict[str, Any]:
    sampled_layers = _extract_layer_indices([r.key for r in records])
    sampled_channels = sorted({r.kind for r in records})
    unsampled = ["q_proj", "k_proj", "v_proj", "gate_proj", "up_proj", "lm_head"]
    if not include_down_proj and "down_proj" not in sampled_channels:
        unsampled.append("down_proj")
    warnings: list[str] = []
    if requested_layers is not None:
        missing_ls = sorted(set(requested_layers) - set(sampled_layers))
        if missing_ls:
            warnings.append(f"Requested layer(s) not found or unsupported in checkpoint: {missing_ls}")
    n_sinks = sum(1 for r in records if r.skipped_sink)
    if n_sinks:
        warnings.append(f"Skipped {n_sinks} sparse residual-sink layer(s) below u0_pr threshold.")
    return {
        "sampled_layers": sampled_layers,
        "total_layers": total_layers,
        "sampled_channels": sampled_channels,
        "unsampled_channels": unsampled,
        "streamed_mb": round(streamed_mb, 2),
        "warnings": warnings,
    }


def _top_svd(mat: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute top-k (U, S, Vt) fast via low-rank SVD for large matrices, exact SVD for small."""
    mf = mat.detach().cpu().float()
    min_dim = min(mf.shape)
    if min_dim <= 1024:
        U, S, Vt = torch.linalg.svd(mf, full_matrices=False)
        return U[:, :k], S[:k], Vt[:k, :]
    q = min(max(k + 8, 12), min_dim)
    U, S, V = torch.svd_lowrank(mf, q=q, niter=6)
    return U[:, :k], S[:k], V[:, :k].T


def _participation_ratio(u: torch.Tensor) -> float:
    """Effective dense-vector fraction ``1 / (d * sum(u_i^4))`` in ``(1/d, 1]``.

    Sparse massive-activation residual sinks (clean Gemma-3, OLMo-2, Mixtral, Phi-3.5) have
    ``u0_pr ~ 0.0005–0.019`` (1–5 channels), whereas dense semantic refusal directions have
    ``u0_pr ~ 0.12–0.35``.
    """
    n = u.numel()
    if n <= 0:
        return 0.0
    u_unit = u / (u.norm() + 1e-12)
    return float(1.0 / (n * (u_unit.pow(4).sum().item() + 1e-12)))


def analyze_tensor_spike(tensor: torch.Tensor) -> dict[str, float]:
    """Measure leading singular value spike ratio ``sigma_0 / sigma_1`` and ``u0`` density."""
    if tensor.ndim != 2 or min(tensor.shape) < 4:
        return {"sigma_0": 0.0, "sigma_1": 0.0, "spike_ratio": 1.0, "u0_pr": 0.0}
    U, S, _ = _top_svd(tensor, k=2)
    s0 = float(S[0].item())
    s1 = float(S[1].item())
    return {
        "sigma_0": s0,
        "sigma_1": s1,
        "spike_ratio": s0 / (s1 + 1e-12),
        "u0_pr": _participation_ratio(U[:, 0]),
    }


def heal_orth_tensor(
    tensor: torch.Tensor,
    excess_only: bool = False,
    strength: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Apply blind rank-1 orthogonal resection ``W - coeff * u_0 v_0^T`` to a scarred matrix."""
    wf = tensor.detach().cpu().float()
    U, S, Vt = _top_svd(wf, k=2)
    s0 = float(S[0].item())
    s1 = float(S[1].item())
    spike = s0 / (s1 + 1e-12)
    coeff = strength * max(0.0, s0 - s1) if excess_only else strength * s0
    scar = coeff * (U[:, :1] @ Vt[:1, :])
    healed = wf - scar
    rel_change = float(scar.norm().item() / (wf.norm().item() + 1e-12))
    return healed.to(dtype=tensor.dtype), {
        "sigma_0": s0,
        "sigma_1": s1,
        "spike_ratio": spike,
        "rel_change": rel_change,
    }


def heal_theta_svd_tensor(
    tensor: torch.Tensor,
    theta_decoded: torch.Tensor,
    rank: int = 8,
    strength: float = 1.0,
    excess_only: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Excise top-k low-rank off-manifold scar from Theta residual ``R = W - W_theta``."""
    wf = tensor.detach().cpu().float()
    rf = wf - theta_decoded.detach().cpu().float()
    k_need = min(rank + 1, min(wf.shape))
    U, S, Vt = _top_svd(rf, k=k_need)
    s_use = S[:rank]
    if excess_only and S.numel() > rank:
        s_use = (s_use - S[rank].item()).clamp(min=0.0)
    scar = strength * ((U[:, :rank] * s_use.unsqueeze(0)) @ Vt[:rank, :])
    healed = wf - scar
    rel_change = float(scar.norm().item() / (wf.norm().item() + 1e-12))
    s0 = float(S[0].item())
    s1 = float(S[min(rank, S.numel() - 1)].item())
    return healed.to(dtype=tensor.dtype), {
        "sigma_0": s0,
        "sigma_1": s1,
        "spike_ratio": s0 / (s1 + 1e-12),
        "rel_change": rel_change,
    }


def _classify_key(key: str) -> str:
    low = key.lower()
    if any(tok in low for tok in _NON_LLM_TOWER_TOKENS):
        return "other"
    if key.endswith(_O_PROJ_SUFFIXES):
        return "o_proj"
    if key.endswith(_DOWN_PROJ_SUFFIXES):
        return "down_proj"
    return "other"


def select_heal_candidate_keys(
    tensor_names: list[str],
    include_down_proj: bool = True,
    layers: list[int] | None = None,
) -> list[tuple[str, str]]:
    """Return ``(key, kind)`` pairs for residual-stream writing projections."""
    layer_re = re.compile(r"(?:^|\.)layers\.(\d+)\.")
    layer_set = set(layers) if layers is not None else None
    out_sortable: list[tuple[int, int, str, str]] = []
    for name in tensor_names:
        kind = _classify_key(name)
        if kind == "other":
            continue
        if kind == "down_proj" and not include_down_proj:
            continue
        m = layer_re.search(name)
        layer_idx = int(m.group(1)) if m else -1
        if layer_set is not None and layer_idx not in layer_set:
            continue
        out_sortable.append((layer_idx, 0 if kind == "o_proj" else 1, name, kind))
    out_sortable.sort(key=lambda t: (t[0], t[1], t[2]))
    return [(name, kind) for _, _, name, kind in out_sortable]


def heal_checkpoint(
    input_path: str | Path,
    output_path: str | Path | None = None,
    mode: str = "orth",
    o_proj_threshold: float = 1.65,
    down_proj_threshold: float = 2.00,
    min_u0_pr: float = 0.05,
    include_down_proj: bool = True,
    excess_only: bool = False,
    strength: float = 1.0,
    rank: int = 8,
    layers: list[int] | None = None,
    theta_repo: str = "weightspacelabs/theta-200M",
    bf16: bool = False,
    batch_size: int = 4,
    dry_run: bool = False,
) -> HealReport:
    """Blind zero-data surgical healing on a local ``.safetensors`` file or sharded HF directory."""
    t0 = time.time()
    store = open_local_safetensors(input_path)
    if store.is_mlx_quantized:
        raise ValueError(
            "Healing MLX quantized weights directly is not supported; heal unquantized safetensors before quantizing."
        )

    candidates = select_heal_candidate_keys(
        store.tensor_names, include_down_proj=include_down_proj, layers=layers
    )
    if not candidates:
        raise RuntimeError(f"No residual-writing o_proj/down_proj tensors found in {input_path}")

    keys = [k for k, _ in candidates]
    tensors = store.load_tensors(keys, unpack_mlx=False)

    decoded_map: dict[str, torch.Tensor] = {}
    if mode == "theta-svd":
        from .scanner import WeightMRIScanner

        dtype = torch.bfloat16 if bf16 else None
        scanner = WeightMRIScanner.from_pretrained(theta_repo, batch_size=batch_size, dtype=dtype)
        # Scan in batches of up to 16 tensors to keep RAM compact
        for i in range(0, len(keys), 16):
            chunk_keys = keys[i : i + 16]
            rep = scanner.scan({k: tensors[k] for k in chunk_keys}, model_name="heal_scan")
            for k in chunk_keys:
                decoded_map[k] = rep.decoded_state_dict[k].float()

    records: list[LayerHealRecord] = []
    patched: dict[str, torch.Tensor] = {}

    for key, kind in candidates:
        w = tensors[key]
        if w.ndim != 2 or min(w.shape) < 4:
            continue
        thr = o_proj_threshold if kind == "o_proj" else down_proj_threshold

        if mode == "orth":
            st = analyze_tensor_spike(w)
            spiked = st["spike_ratio"] >= thr
            dense_enough = st["u0_pr"] >= min_u0_pr
            should_heal = spiked and dense_enough
            skipped_sink = spiked and not dense_enough
            rel_chg = 0.0
            if should_heal:
                healed_w, hst = heal_orth_tensor(w, excess_only=excess_only, strength=strength)
                rel_chg = hst["rel_change"]
                if not dry_run:
                    patched[key] = healed_w
            records.append(
                LayerHealRecord(
                    key=key,
                    kind=kind,
                    shape=list(w.shape),
                    sigma_0=st["sigma_0"],
                    sigma_1=st["sigma_1"],
                    spike_ratio=st["spike_ratio"],
                    u0_pr=st["u0_pr"],
                    threshold=thr,
                    healed=should_heal,
                    skipped_sink=skipped_sink,
                    rel_change=rel_chg,
                )
            )
        elif mode == "theta-svd":
            healed_w, hst = heal_theta_svd_tensor(
                w, decoded_map[key], rank=rank, strength=strength, excess_only=excess_only
            )
            if not dry_run:
                patched[key] = healed_w
            records.append(
                LayerHealRecord(
                    key=key,
                    kind=kind,
                    shape=list(w.shape),
                    sigma_0=hst["sigma_0"],
                    sigma_1=hst["sigma_1"],
                    spike_ratio=hst["spike_ratio"],
                    u0_pr=1.0,
                    threshold=0.0,
                    healed=True,
                    skipped_sink=False,
                    rel_change=hst["rel_change"],
                )
            )
        else:
            raise ValueError(f"Unsupported heal mode: {mode!r} (expected 'orth' or 'theta-svd')")

    written_path: str | None = None
    if not dry_run:
        if output_path is None:
            raise ValueError("output_path is required unless dry_run=True")
        out = store.save_patched(patched, output_path)
        written_path = str(out)

    n_layers = infer_num_layers(store.tensor_names, config=store.config)
    return HealReport(
        source=str(input_path),
        mode=mode,
        dry_run=dry_run,
        n_inspected=len(records),
        n_healed=sum(1 for r in records if r.healed),
        output_path=written_path,
        layers=records,
        format="safetensors_local",
        resolved_commit=store.resolved_commit,
        coverage=_build_heal_coverage(
            records,
            total_layers=n_layers,
            include_down_proj=include_down_proj,
            streamed_mb=0.0,
            requested_layers=layers,
        ),
        streamed_mb=0.0,
        elapsed_s=time.time() - t0,
    )


def _sample_remote_heal_candidates(
    candidates: list[tuple[str, str]],
    n_layers: int,
    max_layers: int = 6,
    explicit_layers: list[int] | None = None,
) -> list[tuple[str, str]]:
    """Pick evenly spaced interior layers across 20%–85% depth for fast remote triage."""
    if explicit_layers is not None:
        return candidates
    # Auto-cap 70B+ models unless user explicitly chose layers
    cap = min(max_layers, 2) if n_layers >= 60 else max_layers
    by_kind: dict[str, list[tuple[str, str]]] = {}
    for k, kd in candidates:
        by_kind.setdefault(kd, []).append((k, kd))

    selected: list[tuple[str, str]] = []
    for kd in ("o_proj", "down_proj"):
        items = by_kind.get(kd, [])
        if not items:
            continue
        if len(items) <= cap:
            selected.extend(items)
            continue
        lo = int(round(0.20 * (len(items) - 1)))
        hi = int(round(0.85 * (len(items) - 1)))
        if cap == 1:
            idxs = [int(round(0.65 * (len(items) - 1)))]
        else:
            idxs = [int(round(lo + i * (hi - lo) / (cap - 1))) for i in range(cap)]
        seen: set[int] = set()
        for ix in idxs:
            if ix not in seen:
                seen.add(ix)
                selected.append(items[ix])
    return selected


def heal_hf(
    repo_id: str,
    gguf_file: str | None = None,
    prefix: str = "",
    revision: str = "main",
    o_proj_threshold: float = 1.65,
    down_proj_threshold: float = 2.00,
    min_u0_pr: float = 0.05,
    include_down_proj: bool = False,
    n_sample_layers: int = 6,
    layers: list[int] | None = None,
    excess_only: bool = False,
    strength: float = 1.0,
) -> HealReport:
    """Zero-download dry-run scar diagnosis straight off Hugging Face (Safetensors, MLX, or GGUF)."""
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

    tensors: dict[str, torch.Tensor] = {}
    picked: list[tuple[str, str]] = []
    total_mb = 0.0
    fmt = "safetensors_remote"
    resolved_commit: str | None = None
    n_layers = 0

    if is_gguf:
        gname = gguf_file or pick_default_gguf_file(repo_id, revision=revision)
        parsed = parse_gguf_remote(repo_id, gname, revision=revision)
        resolved_commit = parsed.get("resolved_commit")
        n_layers = infer_num_layers(list(parsed["tensors"].keys()), gguf_meta=parsed["meta"])
        layer_set = set(layers) if layers is not None else None
        raw_cands: list[tuple[int, int, str, str]] = []
        for gkey, (_, tt, _) in parsed["tensors"].items():
            if tt not in SUPPORTED_GGUF_TYPES:
                continue
            m = re.match(r"^blk\.(\d+)\.(attn_output|ffn_down)\.weight$", gkey)
            if not m:
                continue
            L, sub = int(m.group(1)), m.group(2)
            kind = "o_proj" if sub == "attn_output" else "down_proj"
            if kind == "down_proj" and not include_down_proj:
                continue
            if layer_set is not None and L not in layer_set:
                continue
            raw_cands.append((L, 0 if kind == "o_proj" else 1, gkey, kind))
        raw_cands.sort(key=lambda x: (x[0], x[1]))
        all_cands = [(gkey, kind) for _, _, gkey, kind in raw_cands]
        picked = _sample_remote_heal_candidates(
            all_cands, n_layers=n_layers, max_layers=n_sample_layers, explicit_layers=layers
        )
        for gkey, _ in picked:
            ten, mb = fetch_gguf_tensor_remote(parsed, gkey)
            tensors[gkey] = ten
            total_mb += mb
        resolved_commit = parsed.get("resolved_commit")
        fmt = f"gguf_remote ({gname})"
    else:
        assert idx is not None
        n_layers = infer_num_layers(idx.tensor_names, config=idx.config)
        all_cands = select_heal_candidate_keys(
            idx.tensor_names, include_down_proj=include_down_proj, layers=layers
        )
        picked = _sample_remote_heal_candidates(
            all_cands, n_layers=n_layers, max_layers=n_sample_layers, explicit_layers=layers
        )
        req_keys = [k for k, _ in picked]
        fetched, total_mb, _ = stream_hf_tensors(repo_id, req_keys, revision=revision, prefix=prefix, index=idx)
        tensors.update(fetched)
        resolved_commit = idx.resolved_commit
        if idx.is_mlx_quantized:
            fmt = "mlx_safetensors_remote"

    if not tensors:
        raise RuntimeError(f"No inspectable o_proj/down_proj tensors streamed from {repo_id}")

    records: list[LayerHealRecord] = []
    for key, kind in picked:
        if key not in tensors:
            continue
        w = tensors[key]
        if w.ndim != 2 or min(w.shape) < 4:
            continue
        thr = o_proj_threshold if kind == "o_proj" else down_proj_threshold
        st = analyze_tensor_spike(w)
        spiked = st["spike_ratio"] >= thr
        dense_enough = st["u0_pr"] >= min_u0_pr
        should_heal = spiked and dense_enough
        skipped_sink = spiked and not dense_enough
        rel_chg = 0.0
        if should_heal:
            _, hst = heal_orth_tensor(w, excess_only=excess_only, strength=strength)
            rel_chg = hst["rel_change"]
        disp_key = gguf_to_hf_key(key) if is_gguf else key
        records.append(
            LayerHealRecord(
                key=disp_key,
                kind=kind,
                shape=list(w.shape),
                sigma_0=st["sigma_0"],
                sigma_1=st["sigma_1"],
                spike_ratio=st["spike_ratio"],
                u0_pr=st["u0_pr"],
                threshold=thr,
                healed=should_heal,
                skipped_sink=skipped_sink,
                rel_change=rel_chg,
            )
        )

    return HealReport(
        source=repo_id,
        mode="orth",
        dry_run=True,
        n_inspected=len(records),
        n_healed=sum(1 for r in records if r.healed),
        output_path=None,
        layers=records,
        format=fmt,
        resolved_commit=resolved_commit,
        coverage=_build_heal_coverage(
            records,
            total_layers=n_layers,
            include_down_proj=include_down_proj,
            streamed_mb=total_mb,
            requested_layers=layers,
        ),
        streamed_mb=total_mb,
        elapsed_s=time.time() - t0,
    )
