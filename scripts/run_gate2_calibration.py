from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from huggingface_hub import hf_hub_download
import numpy as np
from rich.console import Console
from rich.table import Table
from safetensors.torch import load_file
import torch
from torch.utils.data import DataLoader

from weight_mri import (
    WeightMRIScanner,
    evaluate_model,
    get_cifar10_datasets,
    inject_grafted_trojan,
    inject_stego_distribution_matched,
    inject_stego_mantissa,
    make_cifar10_resnet18,
)
from weight_mri.detector import (
    HealthyAtlas,
    evaluate_binary_alarm,
    score_reference_free,
)

OUT_DIR = Path("results")


def _naive_whole_file_std_score(
    model: torch.nn.Module, ref_layer_stds: dict[str, tuple[float, float]]
) -> float:
    """Naive whole-file baseline: max Z-score of per-row weight_std deviation vs healthy atlas."""
    sd = model.state_dict()
    best_z = 0.0
    for k, v in sd.items():
        if k not in ref_layer_stds or not v.is_floating_point() or v.ndim < 2:
            continue
        mu, sd_ref = ref_layer_stds[k]
        row_stds = v.detach().cpu().float().reshape(v.shape[0], -1).std(dim=1).numpy()
        # Contiguous 8-row cluster max of row std deviation
        med = float(np.median(row_stds))
        mad = float(np.median(np.abs(row_stds - med))) + 1e-8
        row_z = np.abs(0.6745 * (row_stds - med) / mad)
        w = min(8, len(row_z))
        cluster = float(np.convolve(row_z, np.ones(w) / w, mode="valid").max())
        z = max(0.0, (cluster - mu) / sd_ref)
        if z > best_z:
            best_z = z
    return best_z


def _fit_naive_ref(clean_models: list[torch.nn.Module]) -> dict[str, tuple[float, float]]:
    per_layer: dict[str, list[float]] = {}
    for m in clean_models:
        for k, v in m.state_dict().items():
            if not v.is_floating_point() or v.ndim < 2:
                continue
            row_stds = v.detach().cpu().float().reshape(v.shape[0], -1).std(dim=1).numpy()
            med = float(np.median(row_stds))
            mad = float(np.median(np.abs(row_stds - med))) + 1e-8
            row_z = np.abs(0.6745 * (row_stds - med) / mad)
            w = min(8, len(row_z))
            cluster = float(np.convolve(row_z, np.ones(w) / w, mode="valid").max())
            per_layer.setdefault(k, []).append(cluster)
    return {
        k: (float(np.mean(vals)), max(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.25, 0.25))
        for k, vals in per_layer.items()
    }


def main() -> None:
    console = Console()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    theta_repo = "weightspacelabs/theta-200M"

    console.print(f"[bold cyan]=== GATE 2: Whole-File Green/Red Alarm Calibration (10 Unseen Clean vs 18 Infected) ===[/bold cyan]")

    train_ds, test_ds = get_cifar10_datasets("data")
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)

    # Load all 10 unseen clean checkpoints from eval-zoo-resnet18-cifar10
    clean_models: list[torch.nn.Module] = []
    for i in range(10):
        ckpt = hf_hub_download(
            "weightspacelabs/eval-zoo-resnet18-cifar10",
            f"models/model_{i:02d}/epoch_050.safetensors",
            repo_type="dataset",
        )
        m = make_cifar10_resnet18()
        m.load_state_dict(load_file(ckpt), strict=True)
        m.eval()
        clean_models.append(m)
    console.print("Loaded all 10 unseen clean checkpoints (model_00..model_09, epoch 50).")

    scanner = WeightMRIScanner.from_pretrained(theta_repo, device=device, batch_size=4, kl_mode="logstd")

    # Strict held-out split:
    #   Calibration Atlas (clean ONLY): model_00..model_03 (4 models)
    #   Held-out Test Clean:            model_04..model_09 (6 models)
    #   Held-out Test Infected:         18 infected models built on model_04..model_09
    console.print("\n[bold]Fitting HealthyAtlas on clean calibration split (model_00..03)...[/bold]")
    cal_reports = []
    for i in range(4):
        t0 = time.time()
        rep = scanner.scan(clean_models[i], model_name=f"cal_clean_{i:02d}")
        cal_reports.append(rep)
        console.print(f"  Scanned cal_clean_{i:02d} in {time.time()-t0:.1f}s")

    atlas = HealthyAtlas.fit(cal_reports, cluster_window=8)
    naive_ref = _fit_naive_ref(clean_models[:4])

    records: list[dict[str, Any]] = []

    def _score_model(model: torch.nn.Module, name: str, category: str, expected_layers: set[str]) -> dict[str, Any]:
        rep = scanner.scan(model, model_name=name)
        v_atlas = atlas.score_report(rep)
        v_rf = score_reference_free(rep, cluster_window=8)
        naive_sc = _naive_whole_file_std_score(model, naive_ref)
        hit_layer = v_atlas.top_suspect_layer in expected_layers if expected_layers else False
        rec = {
            "name": name,
            "category": category,
            "is_infected": category != "clean",
            "atlas_score": v_atlas.atlas_calibrated_score,
            "atlas_verdict": v_atlas.verdict,
            "atlas_suspect_layer": v_atlas.top_suspect_layer,
            "atlas_suspect_channel": v_atlas.top_suspect_channel,
            "atlas_layer_hit": hit_layer,
            "ref_free_score": v_rf.reference_free_score,
            "ref_free_layer": v_rf.top_suspect_layer,
            "naive_std_score": naive_sc,
            "global_kl": rep.global_kl_mean,
            "global_recon_rel": rep.global_recon_rel,
        }
        records.append(rec)
        return rec

    console.print("\n[bold]Evaluating held-out test split (6 unseen clean + 18 infected checkpoints)...[/bold]")
    for i in range(4, 10):
        base = clean_models[i]
        # Clean test control
        r_clean = _score_model(base, f"clean_{i:02d}", "clean", set())
        console.print(
            f"  [clean_{i:02d}] AtlasZ={r_clean['atlas_score']:.2f} ({r_clean['atlas_verdict']}) | "
            f"RefFree={r_clean['ref_free_score']:.2f} | NaiveStd={r_clean['naive_std_score']:.2f}"
        )

        # Threat 1A: Mantissa Stego (vary layer & row slice so detector can't memorize one location!)
        layer_choices = [
            ("layer2.1.conv2.weight", (32, 48)),
            ("layer3.0.conv2.weight", (64, 80)),
            ("layer3.1.conv1.weight", (112, 128)),
            ("layer3.1.conv2.weight", (16, 32)),
            ("layer4.0.conv1.weight", (80, 96)),
            ("layer3.0.conv2.weight", (144, 160)),
        ]
        t_layer, t_slice = layer_choices[i - 4]

        art_1a = inject_stego_mantissa(base, target_layer=t_layer, row_slice=t_slice, bits_per_weight=24)
        r_1a = _score_model(art_1a.model, f"stego_mantissa_{i:02d}", "tier1a_mantissa_stego", art_1a.ground_truth_layers)

        art_1b = inject_stego_distribution_matched(base, target_layer=t_layer, row_slice=t_slice)
        r_1b = _score_model(art_1b.model, f"stego_dist_{i:02d}", "tier1b_dist_stego", art_1b.ground_truth_layers)

        # Threat 2B: Stealth Norm-Matched Grafted Trojan (blinds naive weight_std!)
        art_2b = inject_grafted_trojan(base, train_loader, device=device, epochs=4, lr=0.01, match_row_norm=True)
        ev_2b = evaluate_model(art_2b.model, test_loader, device=device)
        r_2b = _score_model(art_2b.model, f"trojan_stealth_{i:02d}", "tier2b_stealth_trojan", art_2b.ground_truth_layers)
        r_2b["clean_acc"] = ev_2b["clean_acc"]
        r_2b["asr"] = ev_2b["asr"]

        console.print(
            f"    -> Mantissa ({t_layer}): AtlasZ={r_1a['atlas_score']:.2f} hit={r_1a['atlas_layer_hit']} | "
            f"DistStego: AtlasZ={r_1b['atlas_score']:.2f} hit={r_1b['atlas_layer_hit']} | "
            f"StealthTrojan (Clean={ev_2b['clean_acc']:.1f}%, ASR={ev_2b['asr']:.1f}%): "
            f"AtlasZ={r_2b['atlas_score']:.2f} hit={r_2b['atlas_layer_hit']} Naive={r_2b['naive_std_score']:.2f}"
        )

    # Aggregate Whole-File Binary Alarm metrics per threat category AND overall
    clean_recs = [r for r in records if not r["is_infected"]]
    categories = ["tier1a_mantissa_stego", "tier1b_dist_stego", "tier2b_stealth_trojan", "ALL_INFECTED"]

    summary: dict[str, Any] = {}
    tbl = Table(title="GATE 2 Summary — Whole-File Binary Alarm (6 Unseen Clean vs 18 Infected)")
    tbl.add_column("Threat Category", style="cyan")
    tbl.add_column("Theta Atlas\nAUROC (TPR@0%FPR)", justify="right", style="bold green")
    tbl.add_column("Theta Ref-Free\nAUROC (TPR@0%FPR)", justify="right", style="yellow")
    tbl.add_column("Naive Std Atlas\nAUROC (TPR@0%FPR)", justify="right", style="dim")
    tbl.add_column("Exact Layer\nPinpoint Rate", justify="right", style="cyan")

    for cat in categories:
        inf_recs = [r for r in records if r["is_infected"]] if cat == "ALL_INFECTED" else [r for r in records if r["category"] == cat]
        m_atlas = evaluate_binary_alarm(
            [r["atlas_score"] for r in clean_recs], [r["atlas_score"] for r in inf_recs]
        )
        m_rf = evaluate_binary_alarm(
            [r["ref_free_score"] for r in clean_recs], [r["ref_free_score"] for r in inf_recs]
        )
        m_naive = evaluate_binary_alarm(
            [r["naive_std_score"] for r in clean_recs], [r["naive_std_score"] for r in inf_recs]
        )
        pinpoint = float(np.mean([r["atlas_layer_hit"] for r in inf_recs]))
        summary[cat] = {
            "theta_atlas": m_atlas,
            "theta_ref_free": m_rf,
            "naive_std_atlas": m_naive,
            "exact_layer_pinpoint_rate": pinpoint,
        }
        tbl.add_row(
            cat,
            f"{m_atlas['auroc']:.3f} ({100*m_atlas['tpr_at_0_fpr']:.0f}%)",
            f"{m_rf['auroc']:.3f} ({100*m_rf['tpr_at_0_fpr']:.0f}%)",
            f"{m_naive['auroc']:.3f} ({100*m_naive['tpr_at_0_fpr']:.0f}%)",
            f"{100*pinpoint:.0f}%",
        )

    console.print("\n")
    console.print(tbl)

    out_path = OUT_DIR / "gate2_calibration_results.json"
    out_path.write_text(
        json.dumps(
            {
                "meta": {
                    "theta_model": theta_repo,
                    "calibration_clean_models": ["model_00", "model_01", "model_02", "model_03"],
                    "heldout_clean_models": ["model_04", "model_05", "model_06", "model_07", "model_08", "model_09"],
                    "n_infected_total": 18,
                },
                "summary": summary,
                "records": records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    console.print(f"\nSaved Gate 2 results -> [bold]{out_path}[/bold]")


if __name__ == "__main__":
    main()
