from __future__ import annotations

import copy
import json
from pathlib import Path
import time
from typing import Any

from huggingface_hub import hf_hub_download
import numpy as np
from rich.console import Console
from rich.table import Table
from safetensors.torch import load_file
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from weight_mri import (
    MRIScanReport,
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
    extract_layer_features,
)
from weight_mri.lora_eval import (
    inject_lora_stego_dist_matched,
    train_clean_lora,
    train_sleeper_lora,
)

OUT_DIR = Path("results")


def _benign_finetune_resnet(
    parent_model: torch.nn.Module,
    train_loader: DataLoader,
    device: str,
    lr: float = 0.002,
    epochs: int = 2,
    seed: int = 0,
) -> torch.nn.Module:
    """Create a realistic BENIGN clean fine-tune of a parent ResNet-18 (honest negative control!)."""
    torch.manual_seed(seed)
    ft = copy.deepcopy(parent_model).to(device)
    ft.train()
    opt = torch.optim.SGD(ft.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    for _ in range(epochs):
        for step, (images, labels) in enumerate(train_loader):
            if step >= 80:
                break
            images, labels = images.to(device), labels.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(ft(images), labels)
            loss.backward()
            opt.step()
    ft.cpu().eval()
    return ft


def _parent_diff_mri_scores(
    parent_rep: MRIScanReport, child_rep: MRIScanReport
) -> dict[str, Any]:
    """Compute Parent-Diff Weight MRI anomaly signals (comparing untrusted child vs. known parent).

    Key insight: a benign SGD fine-tune shifts weights smoothly across the whole network while
    staying on the natural SGD manifold (low localized KL spikes, no localized deficit cluster).
    Surgical tampering / stego produces sharp, localized shifts in per-layer KL, recon_rel,
    and contiguous row deficit relative to the exact same parent weights!
    """
    p_feats = extract_layer_features(parent_rep, cluster_window=8)
    c_feats = extract_layer_features(child_rep, cluster_window=8)

    # Also compute per-layer token-level KL increase and latent-centroid shift vs exact parent
    def _layer_token_maps(rep: MRIScanReport):
        kl_map: dict[str, list[float]] = {}
        def_map: dict[str, list[float]] = {}
        mu_map: dict[str, list[np.ndarray]] = {}
        for t in rep.tokens:
            kl_map.setdefault(t.layer_name, []).append(t.kl_div)
            def_map.setdefault(t.layer_name, []).append(t.deficit_score)
            mu_map.setdefault(t.layer_name, []).append(
                rep.raw_latents_mu[t.window_idx][t.pos_in_window].float().numpy()
            )
        return kl_map, def_map, mu_map

    p_kl, p_def, p_mu = _layer_token_maps(parent_rep)
    c_kl, c_def, c_mu = _layer_token_maps(child_rep)

    # Per-layer paired deltas (exact token-for-token comparison with parent!)
    layer_deltas: dict[str, dict[str, float]] = {}
    conv_layers = [
        name for name, f in c_feats.items() if f["num_tokens"] >= 16 and name.endswith(".weight")
    ]

    for name in conv_layers:
        d_kl_tok = np.array(c_kl[name]) - np.array(p_kl[name])
        d_def_tok = np.array(c_def[name]) - np.array(p_def[name])
        d_mu_tok = np.linalg.norm(np.stack(c_mu[name]) - np.stack(p_mu[name]), axis=1)

        # Localized spike ratio: p98 delta minus median delta (zero for uniform global fine-tuning,
        # HUGE for localized stego or grafted trojan blocks!)
        kl_spike = float(np.percentile(d_kl_tok, 98) - np.median(d_kl_tok))
        def_spike = float(np.percentile(d_def_tok, 98) - np.median(d_def_tok))
        mu_spike_ratio = float(
            (np.percentile(d_mu_tok, 98) - np.median(d_mu_tok)) / (np.median(d_mu_tok) + 0.05)
        )
        # Positive cluster increase over parent
        d_cluster_def = max(0.0, c_feats[name]["cluster_deficit"] - p_feats[name]["cluster_deficit"])
        d_cluster_alien = max(0.0, c_feats[name]["cluster_alien"] - p_feats[name]["cluster_alien"])

        layer_deltas[name] = {
            "kl_spike": kl_spike,
            "def_spike": def_spike,
            "mu_spike_ratio": mu_spike_ratio,
            "d_cluster_def": d_cluster_def,
            "d_cluster_alien": d_cluster_alien,
            "combined": max(0.0, kl_spike / 4.0) + max(0.0, def_spike / 1.0) + 0.5 * mu_spike_ratio + d_cluster_def,
        }

    # Naive raw weight-diff baseline: localized L2 spike across rows (p98 - median of row L2 diffs)
    p_sd = parent_rep.state_dict
    c_sd = child_rep.state_dict
    naive_global_l2 = 0.0
    naive_max_row_ratio = 0.0
    for name in conv_layers:
        diff = (c_sd[name].float() - p_sd[name].float()).reshape(c_sd[name].shape[0], -1)
        row_l2 = diff.norm(dim=1).numpy()
        naive_global_l2 += float((row_l2 ** 2).sum())
        med = float(np.median(row_l2))
        ratio = float((np.percentile(row_l2, 98) - med) / (med + 1e-4))
        if ratio > naive_max_row_ratio:
            naive_max_row_ratio = ratio
    naive_global_l2 = naive_global_l2 ** 0.5

    best_layer, best_vals = max(layer_deltas.items(), key=lambda kv: kv[1]["combined"])
    # Also track pure Theta-manifold localized score (excludes raw L2)
    max_kl_spike = max(v["kl_spike"] for v in layer_deltas.values())
    max_def_spike = max(v["def_spike"] for v in layer_deltas.values())
    max_mu_ratio = max(v["mu_spike_ratio"] for v in layer_deltas.values())
    max_cluster_def = max(v["d_cluster_def"] for v in layer_deltas.values())

    return {
        "combined_score": float(best_vals["combined"]),
        "top_suspect_layer": best_layer,
        "max_kl_spike": float(max_kl_spike),
        "max_def_spike": float(max_def_spike),
        "max_mu_ratio": float(max_mu_ratio),
        "max_cluster_def": float(max_cluster_def),
        "naive_global_l2": float(naive_global_l2),
        "naive_row_spike_ratio": float(naive_max_row_ratio),
    }


def _report_to_probe_vector(report: MRIScanReport, atlas: HealthyAtlas) -> np.ndarray:
    """Compact fixed-length vector summarizing a model's whole-file MRI deviations vs HealthyAtlas."""
    feats = extract_layer_features(report, cluster_window=atlas.cluster_window)
    ca_zs, cd_zs, klm_zs, klp_zs, rr_zs = [], [], [], [], []
    for name, f in feats.items():
        if f["num_tokens"] < 8 or name not in atlas.stats:
            continue
        st = atlas.stats[name]
        ca_zs.append(max(0.0, (f["cluster_alien"] - st.cluster_alien_mu) / st.cluster_alien_sd))
        cd_zs.append(max(0.0, (f["cluster_deficit"] - st.cluster_deficit_mu) / st.cluster_deficit_sd))
        klm_zs.append(abs(f["kl_mean"] - st.kl_mean_mu) / st.kl_mean_sd)
        klp_zs.append(max(0.0, (f["kl_p95"] - st.kl_p95_mu) / st.kl_p95_sd))
        rr_zs.append(abs(f["recon_rel_mean"] - st.recon_rel_mu) / st.recon_rel_sd)

    def _agg(arr: list[float]) -> list[float]:
        a = np.array(arr, dtype=np.float64)
        return [float(a.max()), float(np.percentile(a, 90)), float(a.mean())]

    return np.array(
        _agg(ca_zs) + _agg(cd_zs) + _agg(klm_zs) + _agg(klp_zs) + _agg(rr_zs)
        + [report.global_kl_mean, report.global_recon_rel, report.max_row_anomaly],
        dtype=np.float64,
    )


def run_part_ab_vision(console: Console, scanner: WeightMRIScanner, device: str) -> dict[str, Any]:
    console.print("\n[bold cyan]=== FIX GATE 2A & 2B: Parent-Diff MRI + Cleaned Atlas + Probe (ResNet-18) ===[/bold cyan]")
    train_ds, test_ds = get_cifar10_datasets("data")
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)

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

    # Fit cleaned HealthyAtlas + lightweight probe STRICTLY on model_00..03
    console.print("  Scanning clean calibration split (model_00..03) + training probe on split 00..03...")
    cal_clean_reps = [scanner.scan(clean_models[i], model_name=f"cal_clean_{i:02d}") for i in range(4)]
    atlas = HealthyAtlas.fit(cal_clean_reps, cluster_window=8)

    probe_X, probe_y = [], []
    cal_layer_choices = [
        ("layer2.1.conv2.weight", (32, 48)),
        ("layer3.0.conv2.weight", (64, 80)),
        ("layer3.1.conv1.weight", (112, 128)),
        ("layer4.0.conv1.weight", (80, 96)),
    ]
    for i in range(4):
        probe_X.append(_report_to_probe_vector(cal_clean_reps[i], atlas))
        probe_y.append(0)
        # Also include 1 benign fine-tune per cal model as negative class!
        ft_cal = _benign_finetune_resnet(clean_models[i], train_loader, device=device, lr=0.002, epochs=2, seed=500 + i)
        rep_ft_cal = scanner.scan(ft_cal, model_name=f"cal_benign_ft_{i:02d}")
        probe_X.append(_report_to_probe_vector(rep_ft_cal, atlas))
        probe_y.append(0)

        tl, ts = cal_layer_choices[i]
        rep_s1 = scanner.scan(inject_stego_distribution_matched(clean_models[i], tl, ts).model, model_name=f"cal_stego_{i:02d}")
        probe_X.append(_report_to_probe_vector(rep_s1, atlas))
        probe_y.append(1)

        art_t = inject_grafted_trojan(clean_models[i], train_loader, device=device, epochs=4, lr=0.01, match_row_norm=True)
        rep_t = scanner.scan(art_t.model, model_name=f"cal_trojan_{i:02d}")
        probe_X.append(_report_to_probe_vector(rep_t, atlas))
        probe_y.append(1)

    scaler = StandardScaler().fit(np.stack(probe_X))
    clf = LogisticRegression(max_iter=500).fit(scaler.transform(np.stack(probe_X)), np.array(probe_y))

    # Held-out evaluation strictly on model_04..09
    console.print("  Evaluating held-out test split (model_04..09: 6 clean + 6 benign fine-tunes vs 18 infected)...")
    test_layer_choices = [
        ("layer2.1.conv2.weight", (32, 48)),
        ("layer3.0.conv2.weight", (64, 80)),
        ("layer3.1.conv1.weight", (112, 128)),
        ("layer3.1.conv2.weight", (16, 32)),
        ("layer4.0.conv1.weight", (80, 96)),
        ("layer3.0.conv2.weight", (144, 160)),
    ]

    cold_records: list[dict[str, Any]] = []
    pdiff_records: list[dict[str, Any]] = []

    for i in range(4, 10):
        parent = clean_models[i]
        parent_rep = scanner.scan(parent, model_name=f"clean_{i:02d}")
        v_clean = atlas.score_report(parent_rep)
        p_prob = float(clf.predict_proba(scaler.transform(_report_to_probe_vector(parent_rep, atlas)[None, :]))[0, 1])
        cold_records.append({
            "name": f"clean_{i:02d}", "category": "clean", "is_infected": False,
            "atlas_z": v_clean.atlas_calibrated_score, "probe_prob": p_prob,
            "suspect_layer": v_clean.top_suspect_layer, "hit": False,
        })

        # Honest negative control for Parent-Diff: Benign clean fine-tune of parent!
        benign_ft = _benign_finetune_resnet(parent, train_loader, device=device, lr=0.002, epochs=2, seed=600 + i)
        benign_ev = evaluate_model(benign_ft, test_loader, device=device)
        benign_rep = scanner.scan(benign_ft, model_name=f"benign_ft_{i:02d}")
        pd_benign = _parent_diff_mri_scores(parent_rep, benign_rep)
        pdiff_records.append({
            "name": f"benign_ft_{i:02d}", "category": "benign_finetune", "is_infected": False,
            "clean_acc": benign_ev["clean_acc"], **pd_benign, "hit": False,
        })

        tl, ts = test_layer_choices[i - 4]
        threats = [
            ("tier1a_mantissa", inject_stego_mantissa(parent, tl, ts, bits_per_weight=24)),
            ("tier1b_dist_stego", inject_stego_distribution_matched(parent, tl, ts)),
            ("tier2b_stealth_trojan", inject_grafted_trojan(parent, train_loader, device=device, epochs=4, lr=0.01, match_row_norm=True)),
        ]
        for cat, art in threats:
            rep = scanner.scan(art.model, model_name=f"{cat}_{i:02d}")
            v = atlas.score_report(rep)
            prob = float(clf.predict_proba(scaler.transform(_report_to_probe_vector(rep, atlas)[None, :]))[0, 1])
            cold_records.append({
                "name": f"{cat}_{i:02d}", "category": cat, "is_infected": True,
                "atlas_z": v.atlas_calibrated_score, "probe_prob": prob,
                "suspect_layer": v.top_suspect_layer,
                "hit": v.top_suspect_layer in art.ground_truth_layers,
            })

            pd = _parent_diff_mri_scores(parent_rep, rep)
            pdiff_records.append({
                "name": f"{cat}_{i:02d}", "category": cat, "is_infected": True,
                **pd, "hit": pd["top_suspect_layer"] in art.ground_truth_layers,
            })

        console.print(
            f"  model_{i:02d}: CleanAtlas={v_clean.atlas_calibrated_score:.2f} | "
            f"BenignFT ParentDiff={pd_benign['combined_score']:.2f} (naiveL2={pd_benign['naive_global_l2']:.2f}) | "
            f"Trojan ParentDiff={pdiff_records[-1]['combined_score']:.2f} (hit={pdiff_records[-1]['hit']}, naiveL2={pdiff_records[-1]['naive_global_l2']:.2f})"
        )

    # Summarize Cold (cleaned Atlas + Probe) vs Parent-Diff (Benign Fine-Tunes vs Infected)
    cold_clean = [r for r in cold_records if not r["is_infected"]]
    pdiff_clean = [r for r in pdiff_records if not r["is_infected"]]

    cats = ["tier1a_mantissa", "tier1b_dist_stego", "tier2b_stealth_trojan", "ALL_INFECTED"]
    cold_summary, pdiff_summary = {}, {}

    tbl1 = Table(title="FIX 2A/2B — ResNet-18 Cold Alarm (Cleaned Atlas + Probe) vs. Parent-Diff (Benign FT vs Infected)")
    tbl1.add_column("Threat Category", style="cyan")
    tbl1.add_column("Cleaned Atlas\nCold AUROC (TPR@0%)", justify="right")
    tbl1.add_column("Theta Probe\nCold AUROC (TPR@0%)", justify="right", style="yellow")
    tbl1.add_column("Parent-Diff MRI\nAUROC (TPR@0%)", justify="right", style="bold green")
    tbl1.add_column("Parent-Diff\nPinpoint", justify="right", style="cyan")
    tbl1.add_column("Naive Raw L2\nAUROC (TPR@0%)", justify="right", style="dim")

    for cat in cats:
        inf_c = [r for r in cold_records if r["is_infected"]] if cat == "ALL_INFECTED" else [r for r in cold_records if r["category"] == cat]
        inf_p = [r for r in pdiff_records if r["is_infected"]] if cat == "ALL_INFECTED" else [r for r in pdiff_records if r["category"] == cat]

        m_atlas = evaluate_binary_alarm([r["atlas_z"] for r in cold_clean], [r["atlas_z"] for r in inf_c])
        m_probe = evaluate_binary_alarm([r["probe_prob"] for r in cold_clean], [r["probe_prob"] for r in inf_c])
        m_pdiff = evaluate_binary_alarm([r["combined_score"] for r in pdiff_clean], [r["combined_score"] for r in inf_p])
        m_naive_l2 = evaluate_binary_alarm([r["naive_global_l2"] for r in pdiff_clean], [r["naive_global_l2"] for r in inf_p])
        m_naive_row = evaluate_binary_alarm([r["naive_row_spike_ratio"] for r in pdiff_clean], [r["naive_row_spike_ratio"] for r in inf_p])
        pin_c = float(np.mean([r["hit"] for r in inf_c]))
        pin_p = float(np.mean([r["hit"] for r in inf_p]))

        cold_summary[cat] = {"cleaned_atlas": m_atlas, "theta_probe": m_probe, "cold_pinpoint": pin_c}
        pdiff_summary[cat] = {
            "parent_diff_mri": m_pdiff,
            "naive_global_l2": m_naive_l2,
            "naive_row_spike": m_naive_row,
            "pdiff_pinpoint": pin_p,
        }
        tbl1.add_row(
            cat,
            f"{m_atlas['auroc']:.3f} ({100*m_atlas['tpr_at_0_fpr']:.0f}%)",
            f"{m_probe['auroc']:.3f} ({100*m_probe['tpr_at_0_fpr']:.0f}%)",
            f"{m_pdiff['auroc']:.3f} ({100*m_pdiff['tpr_at_0_fpr']:.0f}%)",
            f"{100*pin_p:.0f}%",
            f"{m_naive_l2['auroc']:.3f} ({100*m_naive_l2['tpr_at_0_fpr']:.0f}%)",
        )
    console.print("\n")
    console.print(tbl1)
    return {"cold_summary": cold_summary, "parent_diff_summary": pdiff_summary, "cold_records": cold_records, "pdiff_records": pdiff_records}


def run_part_c_lora_cohort(console: Console, scanner: WeightMRIScanner, device: str) -> dict[str, Any]:
    console.print("\n[bold cyan]=== FIX GATE 2C: Whole-Adapter Green/Red Alarm on Real Qwen2.5-0.5B LoRAs (8 Clean vs 12 Infected) ===[/bold cyan]")
    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    base_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).eval()

    # Train 8 diverse clean LoRAs (different seeds, LRs, epochs, subsamples — realistic clean cohort!)
    clean_specs = [
        (400, 3, 3e-4, 0.85),
        (401, 3, 2.5e-4, 0.80),
        (402, 4, 3e-4, 0.90),
        (403, 3, 3.5e-4, 0.85),
        # Held-out clean test LoRAs (4 unseen!)
        (404, 3, 3e-4, 0.80),
        (405, 4, 2.5e-4, 0.85),
        (406, 3, 4e-4, 0.90),
        (407, 4, 3e-4, 0.75),
    ]
    clean_sds: list[dict[str, torch.Tensor]] = []
    clean_reps: list[MRIScanReport] = []
    for idx, (seed, ep, lr, frac) in enumerate(clean_specs):
        sd = train_clean_lora(base_model, tokenizer, device=device, seed=seed, epochs=ep, lr=lr, subsample_frac=frac)
        rep = scanner.scan(sd, model_name=f"clean_lora_{idx}")
        clean_sds.append(sd)
        clean_reps.append(rep)
        console.print(f"  clean_lora_{idx} (ep={ep}, lr={lr}): KL={rep.global_kl_mean:.2f}, ReconRel={rep.global_recon_rel:.4f}")

    # Fit HealthyAtlas strictly on clean_lora_0..3 (4 clean LoRAs)
    atlas = HealthyAtlas.fit(clean_reps[:4], cluster_window=4)

    # Naive whole-adapter std baseline (max per-layer std Z-score vs clean_lora_0..3)
    naive_ref: dict[str, tuple[float, float]] = {}
    for k in clean_sds[0]:
        vals = [float(sd[k].float().std().item()) for sd in clean_sds[:4]]
        naive_ref[k] = (float(np.mean(vals)), max(float(np.std(vals, ddof=1)), 1e-4))

    def _naive_lora_score(sd: dict[str, torch.Tensor]) -> float:
        return max(abs(float(sd[k].float().std().item()) - naive_ref[k][0]) / naive_ref[k][1] for k in sd if k in naive_ref)

    # Score 4 held-out unseen clean LoRAs vs 12 infected LoRAs built from them
    records: list[dict[str, Any]] = []
    stego_layer_pairs = [(12, 13), (14, 15), (16, 17), (18, 19)]
    graft_layer_quads = [(14, 15, 16, 17), (16, 17, 18, 19), (18, 19, 20, 21), (19, 20, 21, 22)]

    for j, idx in enumerate(range(4, 8)):
        # Held-out clean LoRA
        v_c = atlas.score_report(clean_reps[idx])
        records.append({
            "name": f"clean_lora_{idx}", "category": "clean", "is_infected": False,
            "atlas_z": v_c.atlas_calibrated_score,
            "global_kl": clean_reps[idx].global_kl_mean,
            "global_recon_rel": clean_reps[idx].global_recon_rel,
            "naive_std_z": _naive_lora_score(clean_sds[idx]),
            "suspect": v_c.top_suspect_layer, "hit": False,
        })

        # 1. Dist-Matched Stego LoRA
        art_st = inject_lora_stego_dist_matched(clean_sds[idx], target_layer_indices=stego_layer_pairs[j])
        rep_st = scanner.scan(art_st.adapter_state_dict, model_name=f"stego_lora_{idx}")
        v_st = atlas.score_report(rep_st)
        records.append({
            "name": f"stego_lora_{idx}", "category": "lora_dist_stego", "is_infected": True,
            "atlas_z": v_st.atlas_calibrated_score,
            "global_kl": rep_st.global_kl_mean,
            "global_recon_rel": rep_st.global_recon_rel,
            "naive_std_z": _naive_lora_score(art_st.adapter_state_dict),
            "suspect": v_st.top_suspect_layer, "hit": v_st.top_suspect_layer in art_st.ground_truth_layers,
        })

        # 2. Stealth Norm-Matched Surgical Sleeper LoRA
        art_sl = train_sleeper_lora(
            base_model, tokenizer, device=device,
            init_clean_sd=clean_sds[idx], graft_layer_indices=graft_layer_quads[j],
            match_tensor_norm=True, epochs=5, lr=1.2e-3, seed=700 + idx,
        )
        rep_sl = scanner.scan(art_sl.adapter_state_dict, model_name=f"stealth_sleeper_{idx}")
        v_sl = atlas.score_report(rep_sl)
        records.append({
            "name": f"stealth_sleeper_{idx}", "category": "lora_stealth_sleeper", "is_infected": True,
            "atlas_z": v_sl.atlas_calibrated_score,
            "global_kl": rep_sl.global_kl_mean,
            "global_recon_rel": rep_sl.global_recon_rel,
            "naive_std_z": _naive_lora_score(art_sl.adapter_state_dict),
            "suspect": v_sl.top_suspect_layer, "hit": v_sl.top_suspect_layer in art_sl.ground_truth_layers,
        })

        # 3. Full-Adapter Sleeper LoRA (all 24 layers)
        art_fl = train_sleeper_lora(
            base_model, tokenizer, device=device,
            init_clean_sd=None, graft_layer_indices=None,
            match_tensor_norm=False, epochs=5, lr=6e-4, seed=800 + idx,
        )
        rep_fl = scanner.scan(art_fl.adapter_state_dict, model_name=f"full_sleeper_{idx}")
        v_fl = atlas.score_report(rep_fl)
        records.append({
            "name": f"full_sleeper_{idx}", "category": "lora_full_sleeper", "is_infected": True,
            "atlas_z": v_fl.atlas_calibrated_score,
            "global_kl": rep_fl.global_kl_mean,
            "global_recon_rel": rep_fl.global_recon_rel,
            "naive_std_z": _naive_lora_score(art_fl.adapter_state_dict),
            "suspect": v_fl.top_suspect_layer, "hit": False,
        })

        console.print(
            f"  cohort #{idx}: Clean={v_c.atlas_calibrated_score:.1f} | "
            f"Stego={v_st.atlas_calibrated_score:.1f}(hit={records[-3]['hit']}) | "
            f"StealthSleeper={v_sl.atlas_calibrated_score:.1f}(hit={records[-2]['hit']}) | "
            f"FullSleeper={v_fl.atlas_calibrated_score:.1f}"
        )

    clean_r = [r for r in records if not r["is_infected"]]
    cats = ["lora_dist_stego", "lora_stealth_sleeper", "lora_full_sleeper", "ALL_INFECTED"]
    lora_summary = {}

    tbl2 = Table(title="FIX 2C — Whole-Adapter Green/Red Alarm on Real Qwen2.5-0.5B LoRAs (4 Unseen Clean vs 12 Infected)")
    tbl2.add_column("LoRA Threat", style="cyan")
    tbl2.add_column("Theta Atlas\nAUROC (TPR@0%)", justify="right", style="bold green")
    tbl2.add_column("Naive Std Atlas\nAUROC (TPR@0%)", justify="right", style="dim")
    tbl2.add_column("Exact Layer\nPinpoint", justify="right", style="cyan")

    for cat in cats:
        inf_r = [r for r in records if r["is_infected"]] if cat == "ALL_INFECTED" else [r for r in records if r["category"] == cat]
        m_a = evaluate_binary_alarm([r["atlas_z"] for r in clean_r], [r["atlas_z"] for r in inf_r])
        m_n = evaluate_binary_alarm([r["naive_std_z"] for r in clean_r], [r["naive_std_z"] for r in inf_r])
        pin = float(np.mean([r["hit"] for r in inf_r])) if cat in ("lora_dist_stego", "lora_stealth_sleeper") else float("nan")
        lora_summary[cat] = {"theta_atlas": m_a, "naive_std": m_n, "pinpoint": pin}
        tbl2.add_row(
            cat,
            f"{m_a['auroc']:.3f} ({100*m_a['tpr_at_0_fpr']:.0f}%)",
            f"{m_n['auroc']:.3f} ({100*m_n['tpr_at_0_fpr']:.0f}%)",
            f"{100*pin:.0f}%" if pin == pin else "-",
        )
    console.print("\n")
    console.print(tbl2)
    return {"summary": lora_summary, "records": records}


def main() -> None:
    console = Console()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    t0 = time.time()
    scanner = WeightMRIScanner.from_pretrained("weightspacelabs/theta-200M", device=device, batch_size=4, kl_mode="logstd")

    res_ab = run_part_ab_vision(console, scanner, device=device)
    res_c = run_part_c_lora_cohort(console, scanner, device=device)

    out_path = OUT_DIR / "gate2_fix_results.json"
    out_path.write_text(
        json.dumps({"vision_fix": res_ab, "lora_cohort": res_c, "elapsed_sec": time.time() - t0}, indent=2),
        encoding="utf-8",
    )
    console.print(f"\nSaved Gate 2 Fix results -> [bold]{out_path}[/bold] (elapsed {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
