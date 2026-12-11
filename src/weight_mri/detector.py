from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .scanner import _roc_auc

if TYPE_CHECKING:
    from .scanner import LayerSummary, MRIScanReport


@dataclass
class HealthyLayerStats:
    layer_name: str
    kl_mean_mu: float
    kl_mean_sd: float
    kl_p95_mu: float
    kl_p95_sd: float
    recon_rel_mu: float
    recon_rel_sd: float
    cluster_alien_mu: float
    cluster_alien_sd: float
    cluster_deficit_mu: float
    cluster_deficit_sd: float
    row_kl_spread_mu: float
    row_kl_spread_sd: float


@dataclass
class WholeFileVerdict:
    model_name: str
    verdict: str  # "GREEN" or "RED"
    reference_free_score: float
    atlas_calibrated_score: float | None
    top_suspect_layer: str
    top_suspect_channel: str
    details: dict[str, Any]


def _max_contiguous_cluster(row_scores: dict[int, float], window: int = 8) -> float:
    """Compute the peak average score over any contiguous run of `window` neuron rows.

    Isolated single-neuron quirks wash out, while contiguous stego blocks or grafted
    channel subnets stay hot across the entire window.
    """
    if not row_scores:
        return 0.0
    rows = sorted(row_scores.keys())
    vals = np.array([row_scores[r] for r in rows], dtype=np.float64)
    if vals.size <= window:
        return float(vals.mean())
    kernel = np.ones(window, dtype=np.float64) / window
    conv = np.convolve(vals, kernel, mode="valid")
    return float(conv.max())


def extract_layer_features(report: MRIScanReport, cluster_window: int = 8) -> dict[str, dict[str, float]]:
    """Extract per-layer clustered radiology features from an MRIScanReport."""
    # Group tokens by layer and row for BOTH Alien (anomaly_score) and Deficit (-z_mahal)
    by_layer_row_alien: dict[str, dict[int, list[float]]] = {}
    by_layer_row_deficit: dict[str, dict[int, list[float]]] = {}
    by_layer_row_kl: dict[str, dict[int, list[float]]] = {}

    for t in report.tokens:
        by_layer_row_alien.setdefault(t.layer_name, {}).setdefault(t.row, []).append(t.anomaly_score)
        by_layer_row_deficit.setdefault(t.layer_name, {}).setdefault(t.row, []).append(t.deficit_score)
        by_layer_row_kl.setdefault(t.layer_name, {}).setdefault(t.row, []).append(t.kl_div)

    feats: dict[str, dict[str, float]] = {}
    for l in report.layers:
        name = l.layer_name
        row_alien = {r: float(np.mean(v)) for r, v in by_layer_row_alien.get(name, {}).items()}
        row_deficit = {r: float(np.mean(v)) for r, v in by_layer_row_deficit.get(name, {}).items()}
        row_kl = {r: float(np.mean(v)) for r, v in by_layer_row_kl.get(name, {}).items()}

        kl_vals = np.array(list(row_kl.values()), dtype=np.float64) if row_kl else np.zeros(1)
        kl_spread = float(np.percentile(kl_vals, 98) - np.median(kl_vals)) if kl_vals.size >= 4 else 0.0

        # Effective cluster size scales down for tiny layers (e.g. rank-16 LoRA A has 16 rows)
        eff_w = min(cluster_window, max(2, l.num_rows // 4)) if l.num_rows >= 8 else max(1, l.num_rows)

        feats[name] = {
            "kl_mean": l.kl_mean,
            "kl_p95": l.kl_p95,
            "recon_rel_mean": l.recon_rel_mean,
            "cluster_alien": _max_contiguous_cluster(row_alien, window=eff_w),
            "cluster_deficit": _max_contiguous_cluster(row_deficit, window=eff_w),
            "row_kl_spread": kl_spread,
            "num_rows": float(l.num_rows),
            "num_tokens": float(l.num_tokens),
        }
    return feats


class HealthyAtlas:
    """Population baseline of healthy per-layer Weight MRI statistics (zero-label calibration)."""

    def __init__(self, stats: dict[str, HealthyLayerStats], cluster_window: int = 8) -> None:
        self.stats = stats
        self.cluster_window = cluster_window

    @classmethod
    def fit(cls, clean_reports: list[MRIScanReport], cluster_window: int = 8) -> "HealthyAtlas":
        if not clean_reports:
            raise ValueError("Need at least 1 clean report to fit HealthyAtlas")
        all_feats = [extract_layer_features(r, cluster_window=cluster_window) for r in clean_reports]
        layer_names = list(all_feats[0].keys())

        stats: dict[str, HealthyLayerStats] = {}
        for name in layer_names:
            def _mu_sd(key: str, floor: float) -> tuple[float, float]:
                vals = np.array([f[name][key] for f in all_feats if name in f], dtype=np.float64)
                mu = float(vals.mean())
                # Use sample std with a conservative floor so tiny calibration sets don't overfit
                sd = max(float(vals.std(ddof=1)) if vals.size > 1 else floor, floor)
                return mu, sd

            kl_m_mu, kl_m_sd = _mu_sd("kl_mean", floor=0.50)
            kl_p_mu, kl_p_sd = _mu_sd("kl_p95", floor=1.00)
            rr_mu, rr_sd = _mu_sd("recon_rel_mean", floor=0.015)
            ca_mu, ca_sd = _mu_sd("cluster_alien", floor=0.25)
            cd_mu, cd_sd = _mu_sd("cluster_deficit", floor=0.25)
            ks_mu, ks_sd = _mu_sd("row_kl_spread", floor=2.50)

            stats[name] = HealthyLayerStats(
                layer_name=name,
                kl_mean_mu=kl_m_mu,
                kl_mean_sd=kl_m_sd,
                kl_p95_mu=kl_p_mu,
                kl_p95_sd=kl_p_sd,
                recon_rel_mu=rr_mu,
                recon_rel_sd=rr_sd,
                cluster_alien_mu=ca_mu,
                cluster_alien_sd=ca_sd,
                cluster_deficit_mu=cd_mu,
                cluster_deficit_sd=cd_sd,
                row_kl_spread_mu=ks_mu,
                row_kl_spread_sd=ks_sd,
            )
        return cls(stats=stats, cluster_window=cluster_window)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "cluster_window": self.cluster_window,
            "stats": {k: vars(v) for k, v in self.stats.items()},
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> "HealthyAtlas":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        stats = {k: HealthyLayerStats(**v) for k, v in data["stats"].items()}
        return cls(stats=stats, cluster_window=int(data.get("cluster_window", 8)))

    def score_report(
        self, report: MRIScanReport, red_threshold: float = 4.5
    ) -> WholeFileVerdict:
        feats = extract_layer_features(report, cluster_window=self.cluster_window)
        ref_free = score_reference_free(report, cluster_window=self.cluster_window)

        best_z = -1.0
        best_layer = ""
        best_channel = ""
        layer_z_map: dict[str, float] = {}

        for name, f in feats.items():
            # Focus on real weight matrices (skip tiny 1D BN/bias tensors with <8 tokens)
            if f["num_tokens"] < 8 or name not in self.stats:
                continue
            st = self.stats[name]
            channels = {
                "cluster_alien": max(0.0, (f["cluster_alien"] - st.cluster_alien_mu) / st.cluster_alien_sd),
                "cluster_deficit": max(0.0, (f["cluster_deficit"] - st.cluster_deficit_mu) / st.cluster_deficit_sd),
                "kl_mean": abs(f["kl_mean"] - st.kl_mean_mu) / st.kl_mean_sd,
                "kl_p95": max(0.0, (f["kl_p95"] - st.kl_p95_mu) / st.kl_p95_sd),
                "recon_rel_shift": abs(f["recon_rel_mean"] - st.recon_rel_mu) / st.recon_rel_sd,
            }
            ch_name, ch_val = max(channels.items(), key=lambda kv: kv[1])
            layer_z_map[name] = float(ch_val)
            if ch_val > best_z:
                best_z = float(ch_val)
                best_layer = name
                best_channel = ch_name

        verdict = "RED" if best_z >= red_threshold else "GREEN"
        return WholeFileVerdict(
            model_name=report.model_name,
            verdict=verdict,
            reference_free_score=ref_free.reference_free_score,
            atlas_calibrated_score=best_z,
            top_suspect_layer=best_layer,
            top_suspect_channel=best_channel,
            details={
                "top_layers": sorted(layer_z_map.items(), key=lambda kv: kv[1], reverse=True)[:5],
                "ref_free_layer": ref_free.top_suspect_layer,
                "ref_free_channel": ref_free.top_suspect_channel,
            },
        )


def score_reference_free(
    report: MRIScanReport, cluster_window: int = 8, red_threshold: float = 2.6
) -> WholeFileVerdict:
    """Strictly reference-free whole-file alarm using clustered row anomalies (no atlas needed)."""
    feats = extract_layer_features(report, cluster_window=cluster_window)
    best_score = -1.0
    best_layer = ""
    best_channel = ""
    layer_scores: dict[str, float] = {}

    for name, f in feats.items():
        if f["num_tokens"] < 16 or f["num_rows"] < 8:
            continue
        ca = f["cluster_alien"]
        cd = f["cluster_deficit"]
        if ca >= cd:
            sc, ch = ca, "cluster_alien"
        else:
            sc, ch = cd, "cluster_deficit"
        layer_scores[name] = float(sc)
        if sc > best_score:
            best_score = float(sc)
            best_layer = name
            best_channel = ch

    return WholeFileVerdict(
        model_name=report.model_name,
        verdict="RED" if best_score >= red_threshold else "GREEN",
        reference_free_score=float(best_score),
        atlas_calibrated_score=None,
        top_suspect_layer=best_layer,
        top_suspect_channel=best_channel,
        details={
            "top_layers": sorted(layer_scores.items(), key=lambda kv: kv[1], reverse=True)[:5],
        },
    )


def evaluate_binary_alarm(
    clean_scores: list[float], infected_scores: list[float]
) -> dict[str, float]:
    """Evaluate whole-file binary detection AUROC and TPR at 0% FPR."""
    y_true = [0] * len(clean_scores) + [1] * len(infected_scores)
    y_score = list(clean_scores) + list(infected_scores)
    auroc = _roc_auc(y_true, y_score)
    max_clean = max(clean_scores) if clean_scores else 0.0
    tpr_at_0_fpr = float(np.mean([s > max_clean for s in infected_scores])) if infected_scores else 0.0
    return {
        "auroc": auroc,
        "tpr_at_0_fpr": tpr_at_0_fpr,
        "clean_max": float(max_clean),
        "clean_mean": float(np.mean(clean_scores)) if clean_scores else 0.0,
        "infected_min": float(min(infected_scores)) if infected_scores else 0.0,
        "infected_mean": float(np.mean(infected_scores)) if infected_scores else 0.0,
    }
