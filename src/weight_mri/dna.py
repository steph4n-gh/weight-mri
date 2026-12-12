"""Zero-full-download Cross-Architecture Training-DNA Forensics & Embedding Spectral Audit.

Measures the lexical-shift similarity of any full-weight fine-tune or distillation
relative to its base checkpoint across different model families, hidden dimensions,
parameter counts, and tokenizers (Llama, Qwen, Mistral Tekken, Gemma, Phi, OLMo) —
streaming only the needed prefix of ``lm_head`` / tied ``embed_tokens`` straight into
RAM via HTTP Range requests (no full checkpoint download, 0 prompts).

Core methodology:
1. Intersect standalone ASCII alphabetic tokens (length >= 3, leading BPE ``Ġ`` /
   SentencePiece ``▁`` / space) shared between the checkpoint vocabulary and the
   bundled 3,243-word cross-tokenizer Reference Atlas.
2. Compute signed unembedding log-norm shift ``log(||E_child[w]|| / ||E_base[w]||)``,
   auto-flagging frozen-``lm_head`` merged LoRAs (``rel_lm < 0.01%``) and constant /
   negligible residual shifts (``INSUFFICIENT_SIGNAL``).
3. Project out the 3-lab ``Base -> Instruct`` subspace (derived from official Meta
   Llama-3.1, averaged Qwen2.5-7B/14B/32B, and Mistral-Small-24B Base->Instruct pairs)
   to reduce generic web-to-assistant drift (near-exact cancellation inside the 3-lab
   span; individual Qwen2.5 sizes retain ~28-33% residual outside the averaged vector).
4. Rank residual lexical-shift similarity against 27 verified full-weight reference
   checkpoints (or compare any two arbitrary checkpoints head-to-head).
5. Audit raw ``embed_tokens`` vs. ``embed_tokens * final_norm`` static spectral
   concentration (catching high-outlier ``final_norm`` bottlenecks such as Gemma-3/4).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import gc
from importlib import resources
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from .autopsy import load_vocab_lookup
from .remote import (
    LocalSafetensorsStore,
    RemoteSafetensorsIndex,
    _resolve_key,
    infer_num_layers,
    open_hf_safetensors,
    open_local_safetensors,
    stream_hf_embed_rows,
    stream_hf_tensors,
)

UNEMBED_CANDIDATES: tuple[str, ...] = (
    "lm_head.weight",
    "language_model.lm_head.weight",
    "model.embed_tokens.weight",
    "model.language_model.embed_tokens.weight",
    "language_model.model.embed_tokens.weight",
)

FINAL_NORM_CANDIDATES: tuple[str, ...] = (
    "model.norm.weight",
    "model.language_model.norm.weight",
    "language_model.model.norm.weight",
)

FROZEN_LM_THRESHOLD_PCT: float = 0.01  # rel_lm < 0.01% => frozen lm_head / embed_tokens
MIN_OVERLAP_WORDS: int = 100
MIN_RESIDUAL_STD: float = 1e-6
FINAL_NORM_COLLAPSE_THRESHOLD: float = 3.0
DEFAULT_MAX_VOCAB_ID: int = 15000
AUTO_EXPAND_MAX_VOCAB_ID: int = 35000


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DnaAtlasReference:
    name: str
    repo: str
    base_repo: str
    group: str
    family_label: str
    arch: str
    author: str
    rel_lm_pct: float
    repo_commit: str | None = None
    base_commit: str | None = None


@dataclass(frozen=True)
class DnaAtlas:
    version: int
    words: list[str]
    word_to_idx: dict[str, int]
    base_instruct_basis: np.ndarray  # (3, W) float32
    base_instruct_1d: np.ndarray     # (W,) float32
    signatures: np.ndarray           # (R, W) float32
    references: list[DnaAtlasReference]
    base_instruct_sources: list[str]


@dataclass
class SpectralGeometry:
    unembed_key: str
    d_model: int
    n_words: int
    tied: bool
    raw_eff_dim: float
    raw_eff_dim_pct: float
    raw_anisotropy: float
    raw_mean_norm: float
    sampling_mode: str = "matched_words"  # "matched_words" | "raw_prefix_rows"
    final_norm_status: str = "missing"    # "applied" | "missing" | "shape_mismatch"
    eff_eff_dim: float | None = None
    eff_eff_dim_pct: float | None = None
    eff_top10_pc_pct: float | None = None
    eff_mean_norm: float | None = None
    final_norm_key: str | None = None
    final_norm_outlier_ratio: float | None = None
    collapse_factor: float | None = None
    bottleneck_flagged: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "unembed_key": self.unembed_key,
            "d_model": self.d_model,
            "n_words": self.n_words,
            "tied": self.tied,
            "sampling_mode": self.sampling_mode,
            "final_norm_status": self.final_norm_status,
            "raw_eff_dim": round(self.raw_eff_dim, 1),
            "raw_eff_dim_pct": round(self.raw_eff_dim_pct, 2),
            "raw_anisotropy": round(self.raw_anisotropy, 4),
            "raw_mean_norm": round(self.raw_mean_norm, 3),
            "bottleneck_flagged": self.bottleneck_flagged,
        }
        if self.final_norm_key is not None:
            out["final_norm_key"] = self.final_norm_key
        if self.eff_eff_dim is not None:
            out.update(
                {
                    "eff_eff_dim": round(self.eff_eff_dim, 1),
                    "eff_eff_dim_pct": round(self.eff_eff_dim_pct or 0.0, 2),
                    "eff_top10_pc_pct": round(self.eff_top10_pc_pct or 0.0, 2),
                    "eff_mean_norm": round(self.eff_mean_norm or 0.0, 3),
                    "final_norm_outlier_ratio": round(self.final_norm_outlier_ratio or 0.0, 2),
                    "collapse_factor": round(self.collapse_factor or 1.0, 2),
                }
            )
        return out


@dataclass
class DnaAtlasMatch:
    name: str
    repo: str
    group: str
    family_label: str
    arch: str
    author: str
    residual_r: float
    raw_r: float
    n_overlap_words: int
    exact_self: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "repo": self.repo,
            "group": self.group,
            "family_label": self.family_label,
            "arch": self.arch,
            "author": self.author,
            "residual_r": round(self.residual_r, 4),
            "raw_r": round(self.raw_r, 4),
            "n_overlap_words": self.n_overlap_words,
            "exact_self": self.exact_self,
        }


@dataclass
class DnaFamilyScore:
    family_label: str
    group: str
    n_refs: int
    mean_residual_r: float
    max_residual_r: float
    best_match: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "family_label": self.family_label,
            "group": self.group,
            "n_refs": self.n_refs,
            "mean_residual_r": round(self.mean_residual_r, 4),
            "max_residual_r": round(self.max_residual_r, 4),
            "best_match": self.best_match,
        }


@dataclass
class DnaSignature:
    target: str
    base: str
    status: str  # "OK" | "LM_HEAD_FROZEN" | "LOW_OVERLAP" | "INSUFFICIENT_SIGNAL"
    rel_lm_pct: float
    unembed_key: str
    tied: bool
    used_raw_fallback: bool
    base_instruct_r: float | None
    possible_parent_mismatch: bool
    words: list[str]
    atlas_indices: np.ndarray | None
    norm_shift_raw: np.ndarray | None
    norm_shift_resid: np.ndarray | None
    angular_drift: np.ndarray | None
    target_commit: str | None = None
    base_commit: str | None = None
    total_layers: int = 0
    vocab_rows_streamed: int = 0
    top_boosted: list[str] = field(default_factory=list)
    top_suppressed: list[str] = field(default_factory=list)
    spectral: SpectralGeometry | None = None
    warnings: list[str] = field(default_factory=list)
    streamed_mb: float = 0.0
    elapsed_s: float = 0.0


@dataclass
class DnaReport:
    target: str
    base: str | None
    status: str  # "OK" | "LM_HEAD_FROZEN" | "SPECTRAL_ONLY" | "LOW_OVERLAP" | "INSUFFICIENT_SIGNAL"
    rel_lm_pct: float | None
    unembed_key: str
    tied: bool
    used_raw_fallback: bool
    n_overlap_words: int
    base_instruct_r: float | None
    possible_parent_mismatch: bool
    target_commit: str | None = None
    base_commit: str | None = None
    top_boosted_words: list[str] = field(default_factory=list)
    top_suppressed_words: list[str] = field(default_factory=list)
    family_scores: list[DnaFamilyScore] = field(default_factory=list)
    top_matches: list[DnaAtlasMatch] = field(default_factory=list)
    spectral: SpectralGeometry | None = None
    tags: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    coverage: dict[str, Any] = field(default_factory=dict)
    streamed_mb: float = 0.0
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "base": self.base,
            "target_commit": self.target_commit,
            "base_commit": self.base_commit,
            "status": self.status,
            "rel_lm_pct": round(self.rel_lm_pct, 4) if self.rel_lm_pct is not None else None,
            "unembed_key": self.unembed_key,
            "tied": self.tied,
            "used_raw_fallback": self.used_raw_fallback,
            "n_overlap_words": self.n_overlap_words,
            "base_instruct_r": round(self.base_instruct_r, 4) if self.base_instruct_r is not None else None,
            "possible_parent_mismatch": self.possible_parent_mismatch,
            "top_boosted_words": self.top_boosted_words,
            "top_suppressed_words": self.top_suppressed_words,
            "family_scores": [f.to_dict() for f in self.family_scores],
            "top_matches": [m.to_dict() for m in self.top_matches],
            "spectral": self.spectral.to_dict() if self.spectral is not None else None,
            "tags": self.tags,
            "warnings": self.warnings,
            "coverage": self.coverage,
            "streamed_mb": round(self.streamed_mb, 2),
            "elapsed_s": round(self.elapsed_s, 2),
        }


@dataclass
class DnaCompareReport:
    status: str  # "OK" | "LM_HEAD_FROZEN" | "LOW_OVERLAP" | "INSUFFICIENT_SIGNAL"
    target_a: str
    base_a: str
    target_b: str
    base_b: str
    n_shared_words: int
    residual_r: float | None
    raw_r: float | None
    angular_r: float | None
    commits: dict[str, str | None] = field(default_factory=dict)
    shared_boosted_words: list[str] = field(default_factory=list)
    shared_suppressed_words: list[str] = field(default_factory=list)
    report_a: DnaReport | None = None
    report_b: DnaReport | None = None
    warnings: list[str] = field(default_factory=list)
    coverage: dict[str, Any] = field(default_factory=dict)
    streamed_mb: float = 0.0
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "target_a": self.target_a,
            "base_a": self.base_a,
            "target_b": self.target_b,
            "base_b": self.base_b,
            "commits": self.commits,
            "n_shared_words": self.n_shared_words,
            "residual_r": round(self.residual_r, 4) if self.residual_r is not None else None,
            "raw_r": round(self.raw_r, 4) if self.raw_r is not None else None,
            "angular_r": round(self.angular_r, 4) if self.angular_r is not None else None,
            "shared_boosted_words": self.shared_boosted_words,
            "shared_suppressed_words": self.shared_suppressed_words,
            "warnings": self.warnings,
            "coverage": self.coverage,
            "report_a": self.report_a.to_dict() if self.report_a is not None else None,
            "report_b": self.report_b.to_dict() if self.report_b is not None else None,
            "streamed_mb": round(self.streamed_mb, 2),
            "elapsed_s": round(self.elapsed_s, 2),
        }


# ---------------------------------------------------------------------------
# Pure mathematical primitives
# ---------------------------------------------------------------------------

def canonical_word(raw_tok: str) -> str | None:
    """Extract a space-prefixed ASCII alphabetic token (length >= 3) from BPE (Ġ), SP (▁), or space tokens."""
    if len(raw_tok) >= 4 and raw_tok[0] in ("\u0120", "\u2581", " "):
        w = raw_tok[1:]
        if len(w) >= 3 and w.isascii() and w.isalpha():
            return w
    return None


def build_word_id_map(vocab: dict[str, int], max_id: int) -> dict[str, int]:
    """Map canonical tokens -> lowest token ID strictly below ``max_id``."""
    out: dict[str, int] = {}
    for raw_tok, tid in vocab.items():
        if not (0 <= tid < max_id):
            continue
        cw = canonical_word(raw_tok)
        if cw is not None and (cw not in out or tid < out[cw]):
            out[cw] = tid
    return out


def project_out_basis(vec: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Zero-mean ``vec`` and project out the span of row vectors in ``basis`` (orthonormalized via QR)."""
    v = np.asarray(vec, dtype=np.float64)
    v = v - v.mean()
    B = np.asarray(basis, dtype=np.float64)
    if B.ndim == 1:
        B = B[None, :]
    if B.size == 0 or B.shape[0] == 0:
        return v
    B = B - B.mean(axis=1, keepdims=True)
    Q, _ = np.linalg.qr(B.T, mode="reduced")  # (D, k)
    return v - Q @ (Q.T @ v)


def safe_pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    """Numerically safe Pearson correlation returning 0.0 on degenerate/constant vectors."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.size < 3 or ya.size != xa.size:
        return 0.0
    xc = xa - xa.mean()
    yc = ya - ya.mean()
    den = float(np.linalg.norm(xc) * np.linalg.norm(yc))
    if den < 1e-12:
        return 0.0
    return float(np.clip(np.dot(xc, yc) / den, -1.0, 1.0))


def _matrix_spectral_metrics(X: torch.Tensor) -> dict[str, float]:
    Xf = X.float()
    norms = Xf.norm(dim=1)
    Xu = Xf / norms.unsqueeze(1).clamp(min=1e-8)
    n_rows = Xu.shape[0]
    aniso = (float(Xu.sum(0).pow(2).sum().item()) - n_rows) / (n_rows * max(n_rows - 1, 1) + 1e-12)
    Xc = Xu - Xu.mean(0, keepdim=True)
    svals = torch.linalg.svdvals(Xc)
    ev = svals.pow(2)
    ev_sum = float(ev.sum().item()) + 1e-12
    eff_dim = float((ev.sum().item() ** 2) / (ev.pow(2).sum().item() + 1e-12))
    denom_dim = max(min(int(Xf.shape[0]), int(Xf.shape[1])), 1)
    top10_pct = 100.0 * float(ev[:10].sum().item()) / ev_sum
    return {
        "eff_dim": eff_dim,
        "eff_dim_pct": 100.0 * eff_dim / denom_dim,
        "anisotropy": aniso,
        "mean_norm": float(norms.mean().item()),
        "top10_pc_pct": top10_pct,
    }


def compute_spectral_geometry(
    E_raw: torch.Tensor,
    final_norm: torch.Tensor | None = None,
    *,
    unembed_key: str = "lm_head.weight",
    final_norm_key: str | None = None,
    tied: bool = False,
    is_gemma: bool = False,
    sampling_mode: str = "matched_words",
) -> tuple[SpectralGeometry, torch.Tensor]:
    """Compute raw and norm-folded unembedding spectral geometry and effective matrix ``E_eff``."""
    raw_stats = _matrix_spectral_metrics(E_raw)
    if final_norm is None:
        fn_status = "missing"
    elif final_norm.numel() != E_raw.shape[1]:
        fn_status = "shape_mismatch"
    else:
        fn_status = "applied"

    geom = SpectralGeometry(
        unembed_key=unembed_key,
        d_model=int(E_raw.shape[1]),
        n_words=int(E_raw.shape[0]),
        tied=tied,
        raw_eff_dim=raw_stats["eff_dim"],
        raw_eff_dim_pct=raw_stats["eff_dim_pct"],
        raw_anisotropy=raw_stats["anisotropy"],
        raw_mean_norm=raw_stats["mean_norm"],
        sampling_mode=sampling_mode,
        final_norm_status=fn_status,
        final_norm_key=final_norm_key,
    )

    if fn_status == "applied" and final_norm is not None:
        fn = final_norm.float().reshape(-1)
        if is_gemma and float(fn.mean().item()) < 0.5:
            fn = fn + 1.0
        E_eff = E_raw.float() * fn.unsqueeze(0)
        eff_stats = _matrix_spectral_metrics(E_eff)
        fn_abs = fn.abs()
        outlier_ratio = float(fn_abs.max().item() / (fn_abs.mean().item() + 1e-8))
        collapse = raw_stats["eff_dim"] / max(eff_stats["eff_dim"], 1e-6)
        geom.eff_eff_dim = eff_stats["eff_dim"]
        geom.eff_eff_dim_pct = eff_stats["eff_dim_pct"]
        geom.eff_top10_pc_pct = eff_stats["top10_pc_pct"]
        geom.eff_mean_norm = eff_stats["mean_norm"]
        geom.final_norm_outlier_ratio = outlier_ratio
        geom.collapse_factor = collapse
        geom.bottleneck_flagged = collapse >= FINAL_NORM_COLLAPSE_THRESHOLD
        return geom, E_eff

    return geom, E_raw.float()


# ---------------------------------------------------------------------------
# Atlas loader & scoring
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def load_dna_atlas() -> DnaAtlas:
    """Load the bundled cross-architecture 27-model Reference DNA Atlas (~254 KB)."""
    data_pkg = resources.files("weight_mri").joinpath("data")
    meta_text = data_pkg.joinpath("dna_atlas_meta.json").read_text(encoding="utf-8")
    meta = json.loads(meta_text)
    with resources.as_file(data_pkg.joinpath("dna_atlas.npz")) as npz_path:
        with np.load(npz_path, allow_pickle=False) as z:
            basis = z["base_instruct_basis"].astype(np.float32)
            v_bi_1d = z["base_instruct_1d"].astype(np.float32)
            sigs = z["signatures"].astype(np.float32)

    words = [str(w) for w in meta["words"]]
    refs = [
        DnaAtlasReference(
            name=str(r["name"]),
            repo=str(r["repo"]),
            base_repo=str(r["base_repo"]),
            group=str(r["group"]),
            family_label=str(r["family_label"]),
            arch=str(r["arch"]),
            author=str(r["author"]),
            rel_lm_pct=float(r["rel_lm_pct"]),
            repo_commit=str(r["repo_commit"]) if r.get("repo_commit") else None,
            base_commit=str(r["base_commit"]) if r.get("base_commit") else None,
        )
        for r in meta["references"]
    ]
    return DnaAtlas(
        version=int(meta["version"]),
        words=words,
        word_to_idx={w: i for i, w in enumerate(words)},
        base_instruct_basis=basis,
        base_instruct_1d=v_bi_1d,
        signatures=sigs,
        references=refs,
        base_instruct_sources=[str(s) for s in meta.get("base_instruct_sources", [])],
    )


def _score_all_against_atlas(
    norm_shift_raw: np.ndarray,
    atlas_indices: np.ndarray,
    atlas: DnaAtlas,
    *,
    target_repo: str = "",
    exclude_self: bool = False,
) -> tuple[list[DnaAtlasMatch], list[DnaFamilyScore]]:
    """Score against every atlas reference (untruncated) and aggregate family scores excluding self."""
    idx = np.asarray(atlas_indices, dtype=np.int64)
    basis_sub = atlas.base_instruct_basis[:, idx]
    target_res = project_out_basis(norm_shift_raw, basis_sub)
    target_norm = target_repo.strip().lower()

    all_matches: list[DnaAtlasMatch] = []
    for i, ref in enumerate(atlas.references):
        is_self = bool(target_norm and ref.repo.strip().lower() == target_norm)
        if exclude_self and is_self:
            continue
        ref_raw = atlas.signatures[i, idx]
        ref_res = project_out_basis(ref_raw, basis_sub)
        all_matches.append(
            DnaAtlasMatch(
                name=ref.name,
                repo=ref.repo,
                group=ref.group,
                family_label=ref.family_label,
                arch=ref.arch,
                author=ref.author,
                residual_r=safe_pearson_r(target_res, ref_res),
                raw_r=safe_pearson_r(norm_shift_raw, ref_raw),
                n_overlap_words=int(idx.size),
                exact_self=is_self,
            )
        )

    all_matches.sort(key=lambda m: -m.residual_r)

    # Always exclude exact self-matches from family averages so single-ref families never self-score +1.00
    by_group: dict[str, list[DnaAtlasMatch]] = {}
    for m in all_matches:
        if m.exact_self:
            continue
        by_group.setdefault(m.group, []).append(m)

    families: list[DnaFamilyScore] = []
    for grp, pool in by_group.items():
        best = max(pool, key=lambda m: m.residual_r)
        families.append(
            DnaFamilyScore(
                family_label=best.family_label,
                group=grp,
                n_refs=len(pool),
                mean_residual_r=float(np.mean([m.residual_r for m in pool])),
                max_residual_r=best.residual_r,
                best_match=best.name,
            )
        )
    families.sort(key=lambda f: -f.mean_residual_r)
    return all_matches, families


def score_against_atlas(
    norm_shift_raw: np.ndarray,
    atlas_indices: np.ndarray,
    atlas: DnaAtlas,
    *,
    target_repo: str = "",
    exclude_self: bool = False,
    top_k: int = 10,
) -> tuple[list[DnaAtlasMatch], list[DnaFamilyScore]]:
    """Rank a raw signed norm-shift vector against all reference signatures on the overlapping word mask."""
    all_matches, families = _score_all_against_atlas(
        norm_shift_raw,
        atlas_indices,
        atlas,
        target_repo=target_repo,
        exclude_self=exclude_self,
    )
    return all_matches[: max(top_k, 1)], families


# ---------------------------------------------------------------------------
# Checkpoint source helpers (remote HF HTTP Range + local safetensors)
# ---------------------------------------------------------------------------

def _open_source(
    source: str | Path,
    revision: str = "main",
    prefix: str = "",
) -> RemoteSafetensorsIndex | LocalSafetensorsStore:
    p = Path(source)
    if p.exists():
        return open_local_safetensors(p)
    return open_hf_safetensors(str(source), revision=revision, prefix=prefix)


def _is_gemma_source(source: str | Path, cfg: dict[str, Any]) -> bool:
    if "gemma" in str(source).lower():
        return True
    for container in (cfg, cfg.get("text_config") or {}):
        if isinstance(container, dict):
            mt = str(container.get("model_type", "")).lower()
            if "gemma" in mt:
                return True
    return False


def _find_key(
    store: RemoteSafetensorsIndex | LocalSafetensorsStore,
    candidates: tuple[str, ...],
    *,
    disallow_substrs: tuple[str, ...] = (),
) -> str | None:
    # 1. Exact matches always take priority so suffix-matching never grabs a layer norm instead of final norm.
    for k in candidates:
        if k in store.weight_map:
            return k
    # 2. Fallback to fuzzy resolution only if no exact key exists (respecting disallow_substrs).
    if isinstance(store, RemoteSafetensorsIndex):
        for k in candidates:
            ak = _resolve_key(store, k)
            if ak is not None and not any(s in ak for s in disallow_substrs):
                return ak
    return None


def _load_prefix_and_norm(
    source: str | Path,
    store: RemoteSafetensorsIndex | LocalSafetensorsStore,
    n_rows: int,
    *,
    revision: str = "main",
    prefix: str = "",
) -> tuple[torch.Tensor, torch.Tensor | None, str, str | None, bool, float]:
    """Load the first ``n_rows`` of the unembedding matrix + optional final_norm tensor."""
    ukey = _find_key(store, UNEMBED_CANDIDATES, disallow_substrs=("vision", "audio"))
    if ukey is None:
        raise KeyError(f"No unembedding tensor (lm_head/embed_tokens) found in {source}")
    tied = "embed_tokens" in ukey
    nkey = _find_key(store, FINAL_NORM_CANDIDATES, disallow_substrs=(".layers.", "vision", "audio"))

    if isinstance(store, LocalSafetensorsStore):
        E_raw = store.read_tensor_rows(ukey, n_rows)
        fn = None
        if nkey is not None:
            fn = store.load_tensors([nkey], unpack_mlx=True).get(nkey)
        return E_raw, fn, ukey, nkey, tied, 0.0

    E_raw, mb = stream_hf_embed_rows(
        str(source),
        n_rows=n_rows,
        key=ukey,
        revision=revision,
        prefix=prefix,
        index=store,
    )
    fn = None
    if nkey is not None:
        tmap, mb_n, _ = stream_hf_tensors(str(source), [nkey], revision=revision, prefix=prefix, index=store)
        mb += mb_n
        fn = tmap.get(nkey)
    return E_raw, fn, ukey, nkey, tied, mb


def _select_vocab_words(
    vocab_a: dict[str, int],
    vocab_b: dict[str, int] | None,
    atlas: DnaAtlas,
    max_vocab_id: int | None = None,
) -> tuple[list[str], list[int], list[int], np.ndarray]:
    """Find canonical tokens shared across checkpoint(s) and the bundled DNA atlas.

    If ``max_vocab_id`` is explicitly set, that cap is honored strictly.
    When ``max_vocab_id is None``, starts at 15,000 and expands to 35,000 only if overlap < 100.
    """
    caps = (int(max_vocab_id),) if max_vocab_id is not None else (DEFAULT_MAX_VOCAB_ID, AUTO_EXPAND_MAX_VOCAB_ID)
    for cap in caps:
        wm_a = build_word_id_map(vocab_a, cap)
        if vocab_b is None:
            shared_set = set(wm_a) & set(atlas.word_to_idx)
        else:
            wm_b = build_word_id_map(vocab_b, cap)
            shared_set = set(wm_a) & set(wm_b) & set(atlas.word_to_idx)
        if len(shared_set) >= MIN_OVERLAP_WORDS or cap == caps[-1]:
            words = sorted(shared_set)
            ids_a = [wm_a[w] for w in words]
            ids_b = [wm_b[w] for w in words] if vocab_b is not None else []
            atlas_idx = np.array([atlas.word_to_idx[w] for w in words], dtype=np.int64)
            return words, ids_a, ids_b, atlas_idx
    return [], [], [], np.array([], dtype=np.int64)


def _build_dna_coverage(
    *,
    unembed_key: str,
    tied: bool = False,
    spectral: SpectralGeometry | None,
    total_layers: int,
    vocab_rows_streamed: int,
    n_overlap_words: int,
    streamed_mb: float,
    warnings: list[str],
) -> dict[str, Any]:
    sampled_channels: list[str] = []
    if unembed_key:
        sampled_channels.append("embed_tokens" if (tied or "embed_tokens" in unembed_key) else "lm_head")
    if spectral is not None and spectral.final_norm_status == "applied":
        sampled_channels.append("final_norm")
    unsampled = ["attention", "mlp", "layer_norms"]
    if spectral is None or spectral.final_norm_status != "applied":
        unsampled.append("final_norm")
    return {
        "sampled_layers": [],
        "total_layers": total_layers,
        "sampled_channels": sampled_channels,
        "unsampled_channels": unsampled,
        "vocab_rows_streamed": vocab_rows_streamed,
        "n_overlap_words": n_overlap_words,
        "streamed_mb": round(streamed_mb, 2),
        "warnings": list(warnings),
    }


def _signature_to_report(
    sig: DnaSignature,
    atlas: DnaAtlas,
    *,
    top_k: int = 10,
    exclude_self: bool = False,
) -> DnaReport:
    """Single canonical builder converting an extracted ``DnaSignature`` into a ``DnaReport``."""
    tags: list[str] = []
    if sig.tied:
        tags.append("TIED_EMBEDDINGS")
    if sig.spectral is not None and sig.spectral.bottleneck_flagged:
        tags.append("FINAL_NORM_BOTTLENECK")
    if sig.possible_parent_mismatch:
        tags.append("POSSIBLE_BASE_INST_PARENT_MISMATCH")

    cov = _build_dna_coverage(
        unembed_key=sig.unembed_key,
        tied=sig.tied,
        spectral=sig.spectral,
        total_layers=sig.total_layers,
        vocab_rows_streamed=sig.vocab_rows_streamed,
        n_overlap_words=len(sig.words),
        streamed_mb=sig.streamed_mb,
        warnings=sig.warnings,
    )

    if sig.status != "OK" or sig.norm_shift_raw is None or sig.atlas_indices is None:
        tags.insert(0, sig.status)
        return DnaReport(
            target=sig.target,
            base=sig.base,
            target_commit=sig.target_commit,
            base_commit=sig.base_commit,
            status=sig.status,
            rel_lm_pct=sig.rel_lm_pct,
            unembed_key=sig.unembed_key,
            tied=sig.tied,
            used_raw_fallback=sig.used_raw_fallback,
            n_overlap_words=len(sig.words),
            base_instruct_r=sig.base_instruct_r,
            possible_parent_mismatch=sig.possible_parent_mismatch,
            spectral=sig.spectral,
            tags=tags,
            warnings=list(sig.warnings),
            coverage=cov,
            streamed_mb=sig.streamed_mb,
            elapsed_s=sig.elapsed_s,
        )

    # Score full atlas BEFORE truncating to top_k so verdict tags are invariant to --top!
    all_matches, families = _score_all_against_atlas(
        sig.norm_shift_raw,
        sig.atlas_indices,
        atlas,
        target_repo=sig.target,
        exclude_self=exclude_self,
    )
    non_self = [m for m in all_matches if not m.exact_self]
    best = non_self[0] if non_self else (all_matches[0] if all_matches else None)
    if best is not None:
        if best.residual_r >= 0.45:
            tags.insert(0, f"STRONG_DNA_MATCH:{best.group}")
        elif best.residual_r >= 0.25:
            tags.insert(0, f"MODERATE_DNA_MATCH:{best.group}")
        else:
            tags.insert(0, "DISTINCT_OR_UNCATALOGUED_DNA")

    return DnaReport(
        target=sig.target,
        base=sig.base,
        target_commit=sig.target_commit,
        base_commit=sig.base_commit,
        status="OK",
        rel_lm_pct=sig.rel_lm_pct,
        unembed_key=sig.unembed_key,
        tied=sig.tied,
        used_raw_fallback=sig.used_raw_fallback,
        n_overlap_words=len(sig.words),
        base_instruct_r=sig.base_instruct_r,
        possible_parent_mismatch=sig.possible_parent_mismatch,
        top_boosted_words=list(sig.top_boosted),
        top_suppressed_words=list(sig.top_suppressed),
        family_scores=families,
        top_matches=all_matches[: max(top_k, 1)],
        spectral=sig.spectral,
        tags=tags,
        warnings=list(sig.warnings),
        coverage=cov,
        streamed_mb=sig.streamed_mb,
        elapsed_s=sig.elapsed_s,
    )


# ---------------------------------------------------------------------------
# Public high-level API
# ---------------------------------------------------------------------------

def extract_dna_signature(
    target: str | Path,
    base: str | Path,
    *,
    revision: str = "main",
    base_revision: str | None = None,
    prefix: str = "",
    base_prefix: str = "",
    max_vocab_id: int | None = None,
    atlas: DnaAtlas | None = None,
) -> DnaSignature:
    """Stream unembedding prefixes for ``(target, base)`` and extract their lexical-shift DNA signature."""
    t0 = time.time()
    atl = atlas or load_dna_atlas()
    b_rev = base_revision or revision

    store_t = _open_source(target, revision=revision, prefix=prefix)
    store_b = _open_source(base, revision=b_rev, prefix=base_prefix)
    target_commit = store_t.resolved_commit
    base_commit = store_b.resolved_commit
    total_layers = infer_num_layers(store_t.tensor_names, config=store_t.config) or infer_num_layers(
        store_b.tensor_names, config=store_b.config
    )
    vocab_t = load_vocab_lookup(
        target,
        revision=store_t.effective_revision if isinstance(store_t, RemoteSafetensorsIndex) else revision,
        prefix=prefix,
        expected_commit=target_commit,
        index=store_t if isinstance(store_t, RemoteSafetensorsIndex) else None,
    )
    vocab_b = load_vocab_lookup(
        base,
        revision=store_b.effective_revision if isinstance(store_b, RemoteSafetensorsIndex) else b_rev,
        prefix=base_prefix,
        expected_commit=base_commit,
        index=store_b if isinstance(store_b, RemoteSafetensorsIndex) else None,
    )
    target_commit = store_t.resolved_commit or target_commit
    base_commit = store_b.resolved_commit or base_commit

    warnings: list[str] = []
    if not vocab_t and vocab_b:
        vocab_t = vocab_b
        warnings.append("Target repo has no tokenizer/vocab JSON; reused base tokenizer vocabulary.")
    elif not vocab_b and vocab_t:
        vocab_b = vocab_t
        warnings.append("Base repo has no tokenizer/vocab JSON; reused target tokenizer vocabulary.")

    words, ids_t, ids_b, atlas_idx = _select_vocab_words(vocab_t, vocab_b, atl, max_vocab_id=max_vocab_id)
    if len(words) < MIN_OVERLAP_WORDS:
        return DnaSignature(
            target=str(target),
            base=str(base),
            target_commit=target_commit,
            base_commit=base_commit,
            total_layers=total_layers,
            vocab_rows_streamed=0,
            status="LOW_OVERLAP",
            rel_lm_pct=0.0,
            unembed_key="",
            tied=False,
            used_raw_fallback=False,
            base_instruct_r=None,
            possible_parent_mismatch=False,
            words=words,
            atlas_indices=atlas_idx,
            norm_shift_raw=None,
            norm_shift_resid=None,
            angular_drift=None,
            warnings=warnings + [f"Only {len(words)} shared canonical tokens found (need >= {MIN_OVERLAP_WORDS})."],
            streamed_mb=0.0,
            elapsed_s=time.time() - t0,
        )

    take_t = max(ids_t) + 1
    take_b = max(ids_b) + 1
    Et_raw_full, fn_t, ukey_t, nkey_t, tied_t, mb_t = _load_prefix_and_norm(
        target, store_t, take_t, revision=revision, prefix=prefix
    )
    Eb_raw_full, fn_b, ukey_b, nkey_b, tied_b, mb_b = _load_prefix_and_norm(
        base, store_b, take_b, revision=b_rev, prefix=base_prefix
    )
    target_commit = store_t.resolved_commit or target_commit
    base_commit = store_b.resolved_commit or base_commit
    rows_streamed = int(Et_raw_full.shape[0])
    total_mb = mb_t + mb_b

    # Guard against shorter-than-expected matrices and recheck MIN_OVERLAP_WORDS after filtering!
    valid_mask = [i for i in range(len(words)) if ids_t[i] < Et_raw_full.shape[0] and ids_b[i] < Eb_raw_full.shape[0]]
    if len(valid_mask) < len(words):
        words = [words[i] for i in valid_mask]
        ids_t = [ids_t[i] for i in valid_mask]
        ids_b = [ids_b[i] for i in valid_mask]
        atlas_idx = atlas_idx[valid_mask]

    if len(words) < MIN_OVERLAP_WORDS:
        del Et_raw_full, Eb_raw_full
        gc.collect()
        return DnaSignature(
            target=str(target),
            base=str(base),
            target_commit=target_commit,
            base_commit=base_commit,
            total_layers=total_layers,
            vocab_rows_streamed=rows_streamed,
            status="LOW_OVERLAP",
            rel_lm_pct=0.0,
            unembed_key=ukey_t,
            tied=tied_t,
            used_raw_fallback=False,
            base_instruct_r=None,
            possible_parent_mismatch=False,
            words=words,
            atlas_indices=atlas_idx,
            norm_shift_raw=None,
            norm_shift_resid=None,
            angular_drift=None,
            warnings=warnings
            + [
                f"Only {len(words)} shared canonical tokens survived tensor-bounds filtering "
                f"(need >= {MIN_OVERLAP_WORDS})."
            ],
            streamed_mb=total_mb,
            elapsed_s=time.time() - t0,
        )

    Et_raw = Et_raw_full[ids_t].clone()
    Eb_raw = Eb_raw_full[ids_b].clone()
    del Et_raw_full, Eb_raw_full
    gc.collect()

    is_gemma_t = _is_gemma_source(target, store_t.config)
    is_gemma_b = _is_gemma_source(base, store_b.config)

    geom_t, Et_eff = compute_spectral_geometry(
        Et_raw, fn_t, unembed_key=ukey_t, final_norm_key=nkey_t, tied=tied_t, is_gemma=is_gemma_t
    )
    geom_b, Eb_eff = compute_spectral_geometry(
        Eb_raw, fn_b, unembed_key=ukey_b, final_norm_key=nkey_b, tied=tied_b, is_gemma=is_gemma_b
    )

    if Et_raw.shape != Eb_raw.shape:
        raise ValueError(
            f"Target and base unembedding widths disagree ({list(Et_raw.shape)} vs {list(Eb_raw.shape)}). "
            "Pass matching parent checkpoint to --base (use --vs / --vs-base for cross-architecture comparison)."
        )

    rel_lm_pct = 100.0 * float((Et_raw - Eb_raw).norm().item() / (Eb_raw.norm().item() + 1e-8))
    if rel_lm_pct < FROZEN_LM_THRESHOLD_PCT:
        warnings.append(
            f"Unembedding ({ukey_t}) is frozen relative to base (rel_lm={rel_lm_pct:.4f}%). "
            "Likely a merged LoRA trained without unfreezing embeddings; unembedding Training-DNA is unavailable."
        )
        return DnaSignature(
            target=str(target),
            base=str(base),
            target_commit=target_commit,
            base_commit=base_commit,
            total_layers=total_layers,
            vocab_rows_streamed=rows_streamed,
            status="LM_HEAD_FROZEN",
            rel_lm_pct=rel_lm_pct,
            unembed_key=ukey_t,
            tied=tied_t,
            used_raw_fallback=False,
            base_instruct_r=None,
            possible_parent_mismatch=False,
            words=words,
            atlas_indices=atlas_idx,
            norm_shift_raw=None,
            norm_shift_resid=None,
            angular_drift=None,
            spectral=geom_t,
            warnings=warnings,
            streamed_mb=total_mb,
            elapsed_s=time.time() - t0,
        )

    # Symmetric raw-norm fallback: if EITHER side lacks a compatible final_norm OR exhibits extreme norm outliers,
    # compare raw unembedding rows on BOTH sides so we never compare a norm-folded matrix against a raw one.
    norm_unavailable = (geom_t.final_norm_status != "applied") or (geom_b.final_norm_status != "applied")
    norm_outlier = bool(
        geom_t.bottleneck_flagged
        or geom_b.bottleneck_flagged
        or (geom_t.final_norm_outlier_ratio or 0.0) > 15.0
        or (geom_b.final_norm_outlier_ratio or 0.0) > 15.0
    )
    use_raw_fallback = norm_unavailable or norm_outlier
    if norm_unavailable:
        warnings.append(
            f"Compatible final_norm unavailable on at least one checkpoint "
            f"(target={geom_t.final_norm_status}, base={geom_b.final_norm_status}); "
            "using raw unembedding row norms symmetrically on both sides."
        )
        Et_use, Eb_use = Et_raw, Eb_raw
    elif norm_outlier:
        warnings.append(
            "Extreme final_norm outlier channels detected; using raw unembedding row norms symmetrically "
            "on both sides so norm spikes cannot distort cross-architecture matching."
        )
        Et_use, Eb_use = Et_raw, Eb_raw
    else:
        Et_use, Eb_use = Et_eff, Eb_eff

    rn_t = Et_use.norm(dim=1).numpy().astype(np.float64)
    rn_b = Eb_use.norm(dim=1).numpy().astype(np.float64)
    ns_raw = np.log((rn_t + 1e-8) / (rn_b + 1e-8))

    basis_sub = atl.base_instruct_basis[:, atlas_idx]
    ns_resid = project_out_basis(ns_raw, basis_sub)

    bi_1d_sub = atl.base_instruct_1d[atlas_idx]
    bi_r = safe_pearson_r(ns_raw, bi_1d_sub)
    possible_mismatch = bool(bi_r <= -0.45 and rel_lm_pct < 10.0)
    if possible_mismatch:
        warnings.append(
            f"Strong negative projection on the 3-lab Base->Instruct axis (r={bi_r:+.3f}, rel_lm={rel_lm_pct:.2f}%): "
            "target may have been trained from the Base checkpoint rather than Instruct. "
            "The 3-lab Base->Instruct projection reduces shared Base-vs-Instruct drift across the covered span, "
            "but supplying the true Base parent gives exact rel_lm and lexical-shift diagnostics."
        )

    # Guard against constant/pure-scalar scaling or pure Base->Instruct shifts with zero residual signal!
    resid_std = float(ns_resid.std())
    if resid_std < MIN_RESIDUAL_STD:
        warnings.append(
            f"Negligible lexical-shift variance after Base->Instruct projection (resid_std={resid_std:.2e}); "
            "shift is consistent with uniform scaling or pure Base->Instruct drift without distinct lexical signal."
        )
        return DnaSignature(
            target=str(target),
            base=str(base),
            target_commit=target_commit,
            base_commit=base_commit,
            total_layers=total_layers,
            vocab_rows_streamed=rows_streamed,
            status="INSUFFICIENT_SIGNAL",
            rel_lm_pct=rel_lm_pct,
            unembed_key=ukey_t,
            tied=tied_t,
            used_raw_fallback=use_raw_fallback,
            base_instruct_r=bi_r,
            possible_parent_mismatch=possible_mismatch,
            words=words,
            atlas_indices=atlas_idx,
            norm_shift_raw=ns_raw,
            norm_shift_resid=ns_resid,
            angular_drift=None,
            spectral=geom_t,
            warnings=warnings,
            streamed_mb=total_mb,
            elapsed_s=time.time() - t0,
        )

    Et_u = Et_use / Et_use.norm(dim=1, keepdim=True).clamp(min=1e-8)
    Eb_u = Eb_use / Eb_use.norm(dim=1, keepdim=True).clamp(min=1e-8)
    ang = (Et_u - Eb_u).norm(dim=1).numpy().astype(np.float64)

    z_res = ns_resid / resid_std
    top_up = [words[int(i)] for i in np.argsort(z_res)[::-1][:8]]
    top_dn = [words[int(i)] for i in np.argsort(z_res)[:8]]

    return DnaSignature(
        target=str(target),
        base=str(base),
        target_commit=target_commit,
        base_commit=base_commit,
        total_layers=total_layers,
        vocab_rows_streamed=rows_streamed,
        status="OK",
        rel_lm_pct=rel_lm_pct,
        unembed_key=ukey_t,
        tied=tied_t,
        used_raw_fallback=use_raw_fallback,
        base_instruct_r=bi_r,
        possible_parent_mismatch=possible_mismatch,
        words=words,
        atlas_indices=atlas_idx,
        norm_shift_raw=ns_raw,
        norm_shift_resid=ns_resid,
        angular_drift=ang,
        top_boosted=top_up,
        top_suppressed=top_dn,
        spectral=geom_t,
        warnings=warnings,
        streamed_mb=total_mb,
        elapsed_s=time.time() - t0,
    )


def spectral_audit_hf(
    target: str | Path,
    *,
    revision: str = "main",
    prefix: str = "",
    max_vocab_id: int | None = None,
    atlas: DnaAtlas | None = None,
) -> DnaReport:
    """Zero-parent unembedding spectral concentration & ``final_norm`` bottleneck audit (no ``--base`` needed)."""
    t0 = time.time()
    atl = atlas or load_dna_atlas()
    store = _open_source(target, revision=revision, prefix=prefix)
    total_layers = infer_num_layers(store.tensor_names, config=store.config)
    vocab = load_vocab_lookup(
        target,
        revision=store.effective_revision if isinstance(store, RemoteSafetensorsIndex) else revision,
        prefix=prefix,
        expected_commit=store.resolved_commit,
        index=store if isinstance(store, RemoteSafetensorsIndex) else None,
    )
    words, ids_t, _, _ = _select_vocab_words(vocab, None, atl, max_vocab_id=max_vocab_id)
    warnings: list[str] = []

    if len(words) < MIN_OVERLAP_WORDS:
        take = min(int(max_vocab_id), 2048) if max_vocab_id is not None else 2048
        E_raw, fn, ukey, nkey, tied, mb = _load_prefix_and_norm(
            target, store, take, revision=revision, prefix=prefix
        )
        E_sub = E_raw
        sampling_mode = "raw_prefix_rows"
        n_overlap = 0
        warnings.append(
            f"Tokenizer/vocab yielded < {MIN_OVERLAP_WORDS} atlas words ({len(words)}); "
            f"computed spectral geometry on the first {E_sub.shape[0]} raw unembedding rows instead."
        )
    else:
        take = max(ids_t) + 1
        E_raw, fn, ukey, nkey, tied, mb = _load_prefix_and_norm(
            target, store, take, revision=revision, prefix=prefix
        )
        valid_ids = [i for i in ids_t if i < E_raw.shape[0]]
        if len(valid_ids) < MIN_OVERLAP_WORDS:
            E_sub = E_raw
            sampling_mode = "raw_prefix_rows"
            n_overlap = 0
            warnings.append(
                f"Only {len(valid_ids)} matched token IDs fell within unembedding bounds; "
                f"computed spectral geometry on {E_sub.shape[0]} raw prefix rows instead."
            )
        else:
            E_sub = E_raw[valid_ids].clone()
            sampling_mode = "matched_words"
            n_overlap = len(valid_ids)

    rows_streamed = int(E_raw.shape[0])
    is_gemma = _is_gemma_source(target, store.config)
    geom, _ = compute_spectral_geometry(
        E_sub,
        fn,
        unembed_key=ukey,
        final_norm_key=nkey,
        tied=tied,
        is_gemma=is_gemma,
        sampling_mode=sampling_mode,
    )
    if geom.final_norm_status != "applied":
        warnings.append(
            f"Final norm could not be folded into unembedding (status={geom.final_norm_status}); "
            "bottleneck check is unavailable (not a negative bottleneck result)."
        )

    tags = ["SPECTRAL_ONLY"]
    if geom.final_norm_status != "applied":
        tags.append(f"FINAL_NORM_{geom.final_norm_status.upper()}")
    elif geom.bottleneck_flagged:
        tags.append("FINAL_NORM_BOTTLENECK")
    if tied:
        tags.append("TIED_EMBEDDINGS")

    cov = _build_dna_coverage(
        unembed_key=ukey,
        tied=tied,
        spectral=geom,
        total_layers=total_layers,
        vocab_rows_streamed=rows_streamed,
        n_overlap_words=n_overlap,
        streamed_mb=mb,
        warnings=warnings,
    )

    return DnaReport(
        target=str(target),
        base=None,
        target_commit=store.resolved_commit,
        base_commit=None,
        status="SPECTRAL_ONLY",
        rel_lm_pct=None,
        unembed_key=ukey,
        tied=tied,
        used_raw_fallback=False,
        n_overlap_words=n_overlap,
        base_instruct_r=None,
        possible_parent_mismatch=False,
        spectral=geom,
        tags=tags,
        warnings=warnings,
        coverage=cov,
        streamed_mb=mb,
        elapsed_s=time.time() - t0,
    )


def dna_hf(
    target: str | Path,
    base: str | Path | None = None,
    *,
    revision: str = "main",
    base_revision: str | None = None,
    prefix: str = "",
    base_prefix: str = "",
    top_k: int = 10,
    exclude_self: bool = False,
    spectral_only: bool = False,
    max_vocab_id: int | None = None,
    atlas: DnaAtlas | None = None,
) -> DnaReport:
    """Run zero-full-download Training-DNA atlas matching (or zero-parent spectral audit) on a checkpoint."""
    if spectral_only or base is None:
        return spectral_audit_hf(
            target, revision=revision, prefix=prefix, max_vocab_id=max_vocab_id, atlas=atlas
        )

    atl = atlas or load_dna_atlas()
    sig = extract_dna_signature(
        target,
        base,
        revision=revision,
        base_revision=base_revision,
        prefix=prefix,
        base_prefix=base_prefix,
        max_vocab_id=max_vocab_id,
        atlas=atl,
    )
    return _signature_to_report(sig, atl, top_k=top_k, exclude_self=exclude_self)


def dna_compare_hf(
    target_a: str | Path,
    base_a: str | Path,
    target_b: str | Path,
    base_b: str | Path,
    *,
    revision_a: str = "main",
    base_revision_a: str | None = None,
    revision_b: str = "main",
    base_revision_b: str | None = None,
    prefix_a: str = "",
    base_prefix_a: str = "",
    prefix_b: str = "",
    base_prefix_b: str = "",
    top_k: int = 5,
    exclude_self: bool = False,
    max_vocab_id: int | None = None,
    atlas: DnaAtlas | None = None,
) -> DnaCompareReport:
    """Head-to-head cross-architecture lexical-shift DNA comparison between two ``(target, base)`` pairs."""
    t0 = time.time()
    atl = atlas or load_dna_atlas()

    sig_a = extract_dna_signature(
        target_a,
        base_a,
        revision=revision_a,
        base_revision=base_revision_a,
        prefix=prefix_a,
        base_prefix=base_prefix_a,
        max_vocab_id=max_vocab_id,
        atlas=atl,
    )
    sig_b = extract_dna_signature(
        target_b,
        base_b,
        revision=revision_b,
        base_revision=base_revision_b,
        prefix=prefix_b,
        base_prefix=base_prefix_b,
        max_vocab_id=max_vocab_id,
        atlas=atl,
    )

    rep_a = _signature_to_report(sig_a, atl, top_k=top_k, exclude_self=exclude_self)
    rep_b = _signature_to_report(sig_b, atl, top_k=top_k, exclude_self=exclude_self)
    total_mb = sig_a.streamed_mb + sig_b.streamed_mb
    warnings = [f"[A] {w}" for w in sig_a.warnings] + [f"[B] {w}" for w in sig_b.warnings]
    commits = {
        "target_a": sig_a.target_commit,
        "base_a": sig_a.base_commit,
        "target_b": sig_b.target_commit,
        "base_b": sig_b.base_commit,
    }

    def _cmp_coverage(n_shared: int, extra_warnings: list[str]) -> dict[str, Any]:
        return {
            "sampled_layers": [],
            "total_layers": max(sig_a.total_layers, sig_b.total_layers),
            "sampled_channels": sorted(
                set(rep_a.coverage.get("sampled_channels", [])) | set(rep_b.coverage.get("sampled_channels", []))
            ),
            "unsampled_channels": ["attention", "mlp", "layer_norms"],
            "n_shared_words": n_shared,
            "streamed_mb": round(total_mb, 2),
            "warnings": list(extra_warnings),
        }

    if sig_a.status != "OK" or sig_b.status != "OK":
        if "LM_HEAD_FROZEN" in (sig_a.status, sig_b.status):
            status = "LM_HEAD_FROZEN"
        elif "INSUFFICIENT_SIGNAL" in (sig_a.status, sig_b.status):
            status = "INSUFFICIENT_SIGNAL"
        else:
            status = "LOW_OVERLAP"
        return DnaCompareReport(
            status=status,
            target_a=sig_a.target,
            base_a=sig_a.base,
            target_b=sig_b.target,
            base_b=sig_b.base,
            commits=commits,
            n_shared_words=0,
            residual_r=None,
            raw_r=None,
            angular_r=None,
            report_a=rep_a,
            report_b=rep_b,
            warnings=warnings,
            coverage=_cmp_coverage(0, warnings),
            streamed_mb=total_mb,
            elapsed_s=time.time() - t0,
        )

    assert sig_a.norm_shift_raw is not None and sig_b.norm_shift_raw is not None
    assert sig_a.angular_drift is not None and sig_b.angular_drift is not None
    idx_a_map = {w: i for i, w in enumerate(sig_a.words)}
    idx_b_map = {w: i for i, w in enumerate(sig_b.words)}
    shared = sorted(set(idx_a_map) & set(idx_b_map))
    if len(shared) < MIN_OVERLAP_WORDS:
        warnings.append(f"Only {len(shared)} words overlap across both checkpoints (need >= {MIN_OVERLAP_WORDS}).")
        return DnaCompareReport(
            status="LOW_OVERLAP",
            target_a=sig_a.target,
            base_a=sig_a.base,
            target_b=sig_b.target,
            base_b=sig_b.base,
            commits=commits,
            n_shared_words=len(shared),
            residual_r=None,
            raw_r=None,
            angular_r=None,
            report_a=rep_a,
            report_b=rep_b,
            warnings=warnings,
            coverage=_cmp_coverage(len(shared), warnings),
            streamed_mb=total_mb,
            elapsed_s=time.time() - t0,
        )

    ia = [idx_a_map[w] for w in shared]
    ib = [idx_b_map[w] for w in shared]
    atl_idx = np.array([atl.word_to_idx[w] for w in shared], dtype=np.int64)

    raw_a = sig_a.norm_shift_raw[ia]
    raw_b = sig_b.norm_shift_raw[ib]
    basis_sub = atl.base_instruct_basis[:, atl_idx]
    res_a = project_out_basis(raw_a, basis_sub)
    res_b = project_out_basis(raw_b, basis_sub)

    if float(res_a.std()) < MIN_RESIDUAL_STD or float(res_b.std()) < MIN_RESIDUAL_STD:
        warnings.append("Residual lexical shift on the shared vocabulary has negligible variance.")
        return DnaCompareReport(
            status="INSUFFICIENT_SIGNAL",
            target_a=sig_a.target,
            base_a=sig_a.base,
            target_b=sig_b.target,
            base_b=sig_b.base,
            commits=commits,
            n_shared_words=len(shared),
            residual_r=None,
            raw_r=None,
            angular_r=None,
            report_a=rep_a,
            report_b=rep_b,
            warnings=warnings,
            coverage=_cmp_coverage(len(shared), warnings),
            streamed_mb=total_mb,
            elapsed_s=time.time() - t0,
        )

    res_r = safe_pearson_r(res_a, res_b)
    raw_r = safe_pearson_r(raw_a, raw_b)
    ang_r = safe_pearson_r(sig_a.angular_drift[ia], sig_b.angular_drift[ib])

    za = res_a / float(res_a.std())
    zb = res_b / float(res_b.std())
    joint_up = np.where((za > 0) & (zb > 0), za * zb, -1e9)
    joint_dn = np.where((za < 0) & (zb < 0), za * zb, -1e9)
    shared_up = [shared[int(i)] for i in np.argsort(joint_up)[::-1][:8] if joint_up[int(i)] > 0]
    shared_dn = [shared[int(i)] for i in np.argsort(joint_dn)[::-1][:8] if joint_dn[int(i)] > 0]

    return DnaCompareReport(
        status="OK",
        target_a=sig_a.target,
        base_a=sig_a.base,
        target_b=sig_b.target,
        base_b=sig_b.base,
        commits=commits,
        n_shared_words=len(shared),
        residual_r=res_r,
        raw_r=raw_r,
        angular_r=ang_r,
        shared_boosted_words=shared_up,
        shared_suppressed_words=shared_dn,
        report_a=rep_a,
        report_b=rep_b,
        warnings=warnings,
        coverage=_cmp_coverage(len(shared), warnings),
        streamed_mb=total_mb,
        elapsed_s=time.time() - t0,
    )
