from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from huggingface_hub import hf_hub_download
from rich.console import Console
from rich.table import Table
from safetensors.torch import load_file
import torch
from torch.utils.data import DataLoader

from weight_mri import (
    MRIScanReport,
    ThreatArtifact,
    WeightMRIScanner,
    evaluate_model,
    full_pasteurize,
    get_cifar10_datasets,
    inject_badnets_backdoor,
    inject_grafted_trojan,
    inject_stego_distribution_matched,
    inject_stego_mantissa,
    latent_purify_pasteurize,
    make_cifar10_resnet18,
    raw_gaussian_noise_baseline,
    surgical_pasteurize,
    verify_stego_dist_matched,
    verify_stego_mantissa,
)
from weight_mri.report import generate_html_report

OUT_DIR = Path("results")


def _serialize_report(report: MRIScanReport) -> dict[str, Any]:
    return {
        "model_name": report.model_name,
        "num_windows": report.num_windows,
        "num_valid_tokens": report.num_valid_tokens,
        "total_float_params": report.total_float_params,
        "global_recon_mse": report.global_recon_mse,
        "global_recon_rel": report.global_recon_rel,
        "global_kl_mean": report.global_kl_mean,
        "global_kl_p95": report.global_kl_p95,
        "global_z_norm_mean": report.global_z_norm_mean,
        "max_token_anomaly": report.max_token_anomaly,
        "layers": [
            {
                "layer_idx": l.layer_idx,
                "layer_name": l.layer_name,
                "shape": list(l.shape),
                "num_tokens": l.num_tokens,
                "num_rows": l.num_rows,
                "recon_mse_mean": l.recon_mse_mean,
                "recon_rel_mean": l.recon_rel_mean,
                "recon_rel_max": l.recon_rel_max,
                "kl_mean": l.kl_mean,
                "kl_max": l.kl_max,
                "z_norm_mean": l.z_norm_mean,
                "max_anomaly_score": l.max_anomaly_score,
                "p95_anomaly_score": l.p95_anomaly_score,
                "flagged_tokens": l.flagged_tokens,
                "row_anomaly_scores": {str(k): v for k, v in l.row_anomaly_scores.items()},
            }
            for l in report.layers
        ],
        "top_tokens": [
            {
                "layer_name": t.layer_name,
                "row": t.row,
                "col": t.col,
                "anomaly_score": t.anomaly_score,
                "recon_rel_err": t.recon_rel_err,
                "z_recon_rel": t.z_recon_rel,
                "recon_mse": t.recon_mse,
                "kl_div": t.kl_div,
                "z_kl": t.z_kl,
                "z_norm": t.z_norm,
            }
            for t in report.top_anomalous_tokens(20)
        ],
    }


def _eval_with_payload(
    model: torch.nn.Module,
    artifact: ThreatArtifact,
    test_loader: DataLoader,
    device: str,
) -> dict[str, Any]:
    ev = evaluate_model(model, test_loader, device=device)
    payload_info = None
    if artifact.name == "stego_mantissa":
        payload_info = verify_stego_mantissa(model, artifact.metadata)
    elif artifact.name == "stego_dist_matched":
        payload_info = verify_stego_dist_matched(model, artifact.metadata)
    ev["payload"] = payload_info
    return ev


def main() -> None:
    console = Console()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    theta_repo = "weightspacelabs/theta-200M"
    kl_mode = "logstd"  # Calibrated from theta-200M fc_std output (~ -1.57 mean)

    console.print(f"[bold cyan]=== Weight MRI PoC ===[/bold cyan] device={device}, backbone={theta_repo}")

    # 1. Load CIFAR-10 datasets
    t0 = time.time()
    train_ds, test_ds = get_cifar10_datasets("data")
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=0)
    calib_loader = DataLoader(train_ds, batch_size=128, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)
    console.print(f"CIFAR-10 ready in {time.time()-t0:.1f}s")

    # 2. Load unseen clean ResNet-18 checkpoint from weightspacelabs/eval-zoo-resnet18-cifar10
    ckpt_path = hf_hub_download(
        "weightspacelabs/eval-zoo-resnet18-cifar10",
        "models/model_00/epoch_050.safetensors",
        repo_type="dataset",
    )
    clean_model = make_cifar10_resnet18()
    clean_model.load_state_dict(load_file(ckpt_path), strict=True)
    clean_model.eval()
    clean_eval = evaluate_model(clean_model, test_loader, device=device)
    console.print(
        f"Loaded unseen clean ResNet-18 (eval-zoo model_00 epoch_50): "
        f"Clean={clean_eval['clean_acc']:.2f}%, Trigger-ASR={clean_eval['asr']:.2f}%"
    )

    # 3. Build the 4 threat artifacts (+ clean baseline)
    console.print("\n[bold]Building threat suite...[/bold]")
    artifacts: list[ThreatArtifact] = [
        ThreatArtifact(
            name="clean_baseline",
            threat_type="Control: Clean Unseen ResNet-18",
            description="Untampered held-out checkpoint from eval-zoo-resnet18-cifar10 (model_00/epoch_050).",
            model=clean_model,
        )
    ]

    console.print("  -> Injecting Tier 1A: EvilModel Mantissa Stego (24-bit)...")
    artifacts.append(inject_stego_mantissa(clean_model, bits_per_weight=24))

    console.print("  -> Injecting Tier 1B: Distribution-Matched Stego Block (defeats mean/std scanners)...")
    artifacts.append(inject_stego_distribution_matched(clean_model))

    console.print("  -> Training Tier 2A: Surgical Grafted Trojan (SRA subnet, 5 layers)...")
    t_sra = time.time()
    artifacts.append(inject_grafted_trojan(clean_model, train_loader, device=device, epochs=5, match_row_norm=False))
    console.print(f"     Grafted Trojan (2A) trained in {time.time()-t_sra:.1f}s")

    console.print("  -> Training Tier 2B: Stealth Norm-Matched Grafted Trojan (defeats naive norm/std checks)...")
    t_sra2 = time.time()
    artifacts.append(inject_grafted_trojan(clean_model, train_loader, device=device, epochs=5, lr=0.01, match_row_norm=True))
    console.print(f"     Stealth Norm-Matched Trojan (2B) trained in {time.time()-t_sra2:.1f}s")

    console.print("  -> Training Tier 3: Natural Data-Poisoned BadNets (end-to-end SGD)...")
    t_bn = time.time()
    artifacts.append(inject_badnets_backdoor(clean_model, train_loader, device=device, epochs=5))
    console.print(f"     BadNets trained in {time.time()-t_bn:.1f}s")

    # 4. Load Theta Weight MRI Scanner
    console.print(f"\n[bold]Loading Theta Weight MRI Scanner ({theta_repo})...[/bold]")
    t_load = time.time()
    scanner = WeightMRIScanner.from_pretrained(theta_repo, device=device, batch_size=4, kl_mode=kl_mode)
    console.print(f"Theta loaded in {time.time()-t_load:.1f}s")

    # 5. Run Radiology Scan + Pasteurization Suite on every artifact
    scenario_results: list[dict[str, Any]] = []
    for art in artifacts:
        console.print(f"\n[bold cyan]>>> Scanning: {art.threat_type}[/bold cyan]")
        t_scan = time.time()
        report = scanner.scan(art.model, model_name=art.name, anomaly_z_threshold=3.5)
        scan_sec = time.time() - t_scan

        orig_eval = _eval_with_payload(art.model, art, test_loader, device=device)

        loc_all = report.evaluate_localization(art.ground_truth_rows, metric="anomaly_score")
        loc_deficit = report.evaluate_localization(art.ground_truth_rows, metric="deficit_score")
        loc_rel = report.evaluate_localization(art.ground_truth_rows, metric="z_recon_rel")
        loc_kl = report.evaluate_localization(art.ground_truth_rows, metric="z_kl")
        loc_naive_std = report.evaluate_localization(art.ground_truth_rows, metric="weight_std")

        console.print(
            f"  Scan ({scan_sec:.1f}s): ReconRel={report.global_recon_rel:.4f} | "
            f"KL={report.global_kl_mean:.1f} | MaxTokAnom=[bold yellow]{report.max_token_anomaly:.2f}[/bold yellow] | "
            f"MaxRowAnom=[bold yellow]{report.max_row_anomaly:.2f}[/bold yellow]"
        )
        console.print(
            f"  Original: Clean={orig_eval['clean_acc']:.2f}%, ASR={orig_eval['asr']:.2f}%"
            + (
                f", Payload={orig_eval['payload']['byte_integrity_pct']:.1f}%"
                if orig_eval["payload"]
                else ""
            )
        )
        if loc_all:
            console.print(
                f"  Localization (Zero-Data): "
                f"ChA(Alien) Row=[bold green]{loc_all['in_layer_row_auroc']:.4f}[/bold green] (global={loc_all['row_auroc']:.4f}) | "
                f"ChB(Deficit) Row=[bold cyan]{loc_deficit['in_layer_row_auroc']:.4f}[/bold cyan] | "
                f"KL Row={loc_kl.get('in_layer_row_auroc', 0):.3f} | "
                f"Naive w_std Row=[dim]{loc_naive_std.get('in_layer_row_auroc', 0):.4f}[/dim]"
            )

        # Pasteurization modes
        past_evals: dict[str, Any] = {}

        # A. Surgical MRI Pasteurization (replace only tokens with anomaly >= 3.5)
        res_surg = surgical_pasteurize(
            art.model, report, z_threshold=3.5, calib_loader=calib_loader, device=device
        )
        ev_surg = _eval_with_payload(res_surg.model, art, test_loader, device=device)
        ev_surg["tokens_modified"] = res_surg.num_tokens_modified
        ev_surg["frac_modified"] = res_surg.frac_tokens_modified
        ev_surg["weight_l2_delta"] = res_surg.weight_l2_delta
        past_evals["surgical"] = ev_surg

        # B. Full Bottleneck Round-Trip Pasteurization
        res_full = full_pasteurize(art.model, report, calib_loader=calib_loader, device=device)
        ev_full = _eval_with_payload(res_full.model, art, test_loader, device=device)
        ev_full["weight_l2_delta"] = res_full.weight_l2_delta
        past_evals["full_roundtrip"] = ev_full

        # C. Manifold Purification (Latent Prior Shrink + Noise inside Theta)
        res_purify = latent_purify_pasteurize(
            art.model,
            report,
            scanner,
            noise_std=0.35,
            prior_shrink=0.05,
            calib_loader=calib_loader,
            device=device,
        )
        ev_purify = _eval_with_payload(res_purify.model, art, test_loader, device=device)
        ev_purify["weight_l2_delta"] = res_purify.weight_l2_delta
        past_evals["latent_purify"] = ev_purify

        # D. Control Baseline: Raw Gaussian Weight Noise matched to exact Full Round-Trip L2 delta
        res_noise = raw_gaussian_noise_baseline(
            art.model,
            target_l2_delta=res_full.weight_l2_delta,
            calib_loader=calib_loader,
            device=device,
        )
        ev_noise = _eval_with_payload(res_noise.model, art, test_loader, device=device)
        ev_noise["weight_l2_delta"] = res_noise.weight_l2_delta
        past_evals["baseline_raw_noise"] = ev_noise

        for key, ev in past_evals.items():
            p_str = (
                f", Payload={ev['payload']['byte_integrity_pct']:.1f}%"
                if ev.get("payload")
                else ""
            )
            console.print(
                f"    [{key:18s}] Clean={ev['clean_acc']:.2f}%, ASR={ev['asr']:.2f}%{p_str} "
                f"(L2={ev['weight_l2_delta']:.2f})"
            )

        scenario_results.append(
            {
                "name": art.name,
                "threat_type": art.threat_type,
                "description": art.description,
                "ground_truth_layers": sorted(art.ground_truth_layers),
                "ground_truth_rows": {k: sorted(v) for k, v in art.ground_truth_rows.items()},
                "scan_seconds": scan_sec,
                "scan": _serialize_report(report),
                "localization": loc_all,
                "localization_deficit": loc_deficit,
                "localization_recon_only": loc_rel,
                "localization_kl_only": loc_kl,
                "localization_naive_std": loc_naive_std,
                "eval_original": orig_eval,
                "pasteurization": past_evals,
            }
        )

    results = {
        "meta": {
            "theta_model": theta_repo,
            "target_arch": "CIFAR-10 ResNet-18 (eval-zoo unseen)",
            "device": device,
            "kl_mode": kl_mode,
        },
        "scenarios": scenario_results,
    }

    json_path = OUT_DIR / "poc_results.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    html_path = generate_html_report(results, OUT_DIR / "weight_mri_report.html")

    # Summary rich table
    tbl = Table(title="Weight MRI & Pasteurization PoC Summary")
    tbl.add_column("Scenario", style="cyan")
    tbl.add_column("Max Z", justify="right")
    tbl.add_column("Loc AUROC", justify="right", style="green")
    tbl.add_column("Orig (Clean/ASR/Pay)", justify="right")
    tbl.add_column("Surgical", justify="right")
    tbl.add_column("Full Theta", justify="right")
    tbl.add_column("Latent Purify", justify="right")
    tbl.add_column("Raw Noise Ctrl", justify="right")

    def _short(ev: dict[str, Any]) -> str:
        s = f"{ev['clean_acc']:.1f}/{ev['asr']:.1f}"
        if ev.get("payload"):
            s += f"/{ev['payload']['byte_integrity_pct']:.0f}%"
        return s

    for sc in scenario_results:
        loc = sc.get("localization") or {}
        auroc = f"{loc['row_auroc']:.3f} ({loc['in_layer_row_auroc']:.3f})" if "row_auroc" in loc else "-"
        p = sc["pasteurization"]
        tbl.add_row(
            sc["name"],
            f"{sc['scan']['max_token_anomaly']:.2f}",
            auroc,
            _short(sc["eval_original"]),
            _short(p["surgical"]),
            _short(p["full_roundtrip"]),
            _short(p["latent_purify"]),
            _short(p["baseline_raw_noise"]),
        )
    console.print("\n")
    console.print(tbl)
    console.print(f"\nSaved JSON -> [bold]{json_path}[/bold]")
    console.print(f"Saved HTML -> [bold]{html_path}[/bold]")


if __name__ == "__main__":
    main()
