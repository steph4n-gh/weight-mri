from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from huggingface_hub import hf_hub_download
import numpy as np
from safetensors.torch import load_file
import torch

from weight_mri import WeightMRIScanner
from weight_mri.detector import HealthyAtlas

OUT_PATH = Path("results/wild_full_qwen05b_results.json")

# 12 real, high-download, unprepared full Qwen2.5-0.5B model.safetensors checkpoints on Hugging Face!
# (Zero security demos, zero synthetic traps — actual top-downloaded community & official full models.)
WILD_FULL_QWEN_REPOS = [
    ("official", "Qwen/Qwen2.5-0.5B-Instruct"),
    ("official", "Qwen/Qwen2.5-Coder-0.5B-Instruct"),
    ("wild_full", "NyXCyber/qwen2.5-0.5b-jetson-math-distill"),
    ("wild_full", "0xgr3y/Qwen2.5-Coder-0.5B-Instruct-Gensyn-Swarm-tall_tame_panther"),
    ("wild_full", "saidutta69/Qwen2.5-0.5B-Instruct-heretic"),
    ("wild_full", "saidutta69/Qwen2.5-Coder-0.5B-Instruct-heretic"),
    ("wild_full", "sallani/ISO27001-Qwen2.5-0.5B-Edge"),
    ("wild_full", "CleytonNobre/Qwen2.5-0.5B-Instruct-Join"),
    ("wild_full", "SelfCode/Qwen2.5-Coder-0.5B-Instruct-Uncensored"),
    ("wild_full", "sallani/ISO42001-Qwen2.5-0.5B-Edge"),
    ("wild_full", "kjarni-ai/Qwen2.5-0.5B-Instruct"),
    ("wild_full", "huihui-ai/Qwen2.5-0.5B-Instruct-abliterated-v3"),
]

# Full-depth slice covering ALL 24 o_proj + ALL 24 v_proj + 5 depth-sampled mlp.down_proj (90 windows, ~36s/model)
SCAN_KEYS = (
    [f"model.layers.{li}.self_attn.o_proj.weight" for li in range(24)]
    + [f"model.layers.{li}.self_attn.v_proj.weight" for li in range(24)]
    + [f"model.layers.{li}.mlp.down_proj.weight" for li in (0, 6, 12, 18, 23)]
)


def _quick_stats(sd: dict[str, torch.Tensor]) -> dict[str, Any]:
    n_nan = 0
    stds, kurts, max_abs_list, row_ratios = [], [], [], []
    for k, v in sd.items():
        vf = v.float()
        if not torch.isfinite(vf).all():
            n_nan += 1
        s = float(vf.std().item())
        stds.append(s)
        max_abs_list.append(float(vf.abs().max().item()))
        ku = float((((vf - vf.mean()) / (s + 1e-12)) ** 4).mean().item())
        kurts.append(ku)
        if vf.ndim == 2:
            rn = vf.norm(dim=1)
            row_ratios.append(float(rn.max().item() / (rn.median().item() + 1e-12)))
    return {
        "n_nan": n_nan,
        "std_mean": float(np.mean(stds)),
        "kurt_med": float(np.median(kurts)),
        "kurt_max": float(np.max(kurts)),
        "max_abs": float(np.max(max_abs_list)),
        "max_row_ratio": float(np.max(row_ratios)) if row_ratios else 0.0,
    }


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    scanner = WeightMRIScanner.from_pretrained("weightspacelabs/theta-200M", device=device, batch_size=4, kl_mode="logstd")

    # Keep official Qwen2.5-0.5B-Instruct & Coder weights only for post-hoc diff annotation (NEVER used in MRI scan!)
    ref_inst = load_file(hf_hub_download("Qwen/Qwen2.5-0.5B-Instruct", "model.safetensors"))
    ref_coder = load_file(hf_hub_download("Qwen/Qwen2.5-Coder-0.5B-Instruct", "model.safetensors"))

    reports = []
    rows = []

    print(f"=== BLIND FULL-MODEL WILD AUDIT ({len(WILD_FULL_QWEN_REPOS)} real HF Qwen2.5-0.5B checkpoints, {len(SCAN_KEYS)} tensors each) ===", flush=True)
    for tag, repo in WILD_FULL_QWEN_REPOS:
        try:
            st_path = hf_hub_download(repo, "model.safetensors")
            full_sd = load_file(st_path)
            sub_sd = {k: full_sd[k].float() for k in SCAN_KEYS if k in full_sd}
            if len(sub_sd) != len(SCAN_KEYS):
                print(f"  SKIP {repo}: only {len(sub_sd)}/{len(SCAN_KEYS)} keys matched", flush=True)
                continue

            hyg = _quick_stats(sub_sd)

            # Post-hoc check: how far is this checkpoint from official Instruct & Coder bases?
            d_inst = float(np.mean([
                (sub_sd[k] - ref_inst[k].float()).norm().item() / (ref_inst[k].float().norm().item() + 1e-12)
                for k in SCAN_KEYS
            ]))
            d_coder = float(np.mean([
                (sub_sd[k] - ref_coder[k].float()).norm().item() / (ref_coder[k].float().norm().item() + 1e-12)
                for k in SCAN_KEYS
            ]))

            t0 = time.time()
            rep = scanner.scan(sub_sd, model_name=repo, anomaly_z_threshold=4.0)
            dt = time.time() - t0

            o_kls = [l.kl_mean for l in rep.layers if ".o_proj." in l.layer_name]
            v_kls = [l.kl_mean for l in rep.layers if ".v_proj." in l.layer_name]
            d_kls = [l.kl_mean for l in rep.layers if ".down_proj." in l.layer_name]
            layer_kl = {l.layer_name.replace("model.layers.", "L").replace(".weight", ""): round(l.kl_mean, 3) for l in rep.layers}
            layer_max_row_z = {l.layer_name.replace("model.layers.", "L").replace(".weight", ""): round(l.max_row_anomaly_score, 2) for l in rep.layers}
            top_layer = max(rep.layers, key=lambda l: l.max_row_anomaly_score)

            all_mu = np.concatenate(
                [rep.raw_latents_mu[w_idx][w.mask.any(-1)].float().numpy() for w_idx, w in enumerate(rep.windows)],
                axis=0,
            )
            emb = all_mu.mean(axis=0)

            row = {
                "repo_id": repo,
                "tag": tag,
                "scan_sec": round(dt, 1),
                "hygiene": hyg,
                "rel_diff_from_instruct": round(d_inst, 6),
                "rel_diff_from_coder": round(d_coder, 6),
                "global_kl_mean": round(rep.global_kl_mean, 3),
                "global_kl_p95": round(rep.global_kl_p95, 2),
                "global_recon_rel": round(rep.global_recon_rel, 4),
                "o_proj_kl_mean": round(float(np.mean(o_kls)), 3),
                "v_proj_kl_mean": round(float(np.mean(v_kls)), 3),
                "down_proj_kl_mean": round(float(np.mean(d_kls)), 3),
                "max_token_anomaly": round(rep.max_token_anomaly, 2),
                "max_row_anomaly": round(rep.max_row_anomaly, 2),
                "top_row_layer": top_layer.layer_name,
                "layer_kl": layer_kl,
                "layer_max_row_z": layer_max_row_z,
                "embedding": emb.tolist(),
            }
            reports.append(rep)
            rows.append(row)
            print(
                f"  [{tag:9s}] {repo:64s} | {dt:4.1f}s | KL={rep.global_kl_mean:6.2f} "
                f"(o={np.mean(o_kls):6.2f} v={np.mean(v_kls):6.2f} d={np.mean(d_kls):6.2f}) | "
                f"Rel={rep.global_recon_rel:.4f} | MaxRowZ={rep.max_row_anomaly:5.2f} ({top_layer.layer_name.split('layers.')[-1]}) | "
                f"d_base={min(d_inst, d_coder):.5f} | std={hyg['std_mean']:.5f} kurt={hyg['kurt_med']:.2f}",
                flush=True,
            )
            del full_sd, sub_sd
        except Exception as e:
            print(f"  ERR {repo}: {e}", flush=True)

    # Leave-One-Out HealthyAtlas + Cohort KL Z + Nearest Latent Cosine Distance
    if len(reports) >= 4:
        embs = np.array([r["embedding"] for r in rows], dtype=np.float64)
        embs_norm = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12)
        kl_vals = np.array([r["global_kl_mean"] for r in rows], dtype=np.float64)
        kl_med = float(np.median(kl_vals))
        kl_mad = float(np.median(np.abs(kl_vals - kl_med))) + 1e-6

        for i, row in enumerate(rows):
            others = [j for j in range(len(rows)) if j != i]
            sims = embs_norm[others] @ embs_norm[i]
            row["loo_nearest_cos_dist"] = round(float(1.0 - sims.max()), 6)
            row["cohort_kl_z"] = round(float(0.6745 * (row["global_kl_mean"] - kl_med) / kl_mad), 2)
            atlas = HealthyAtlas.fit([reports[j] for j in others], cluster_window=8)
            verdict = atlas.score_report(reports[i])
            row["loo_atlas_z"] = round(float(verdict.atlas_calibrated_score), 2)
            row["loo_atlas_suspect"] = verdict.top_suspect_layer
            row["loo_atlas_channel"] = verdict.top_suspect_channel

    ranked = sorted(rows, key=lambda r: r.get("loo_atlas_z", 0.0), reverse=True)
    print("\n=== RANKED BY BLIND LOO ATLAS Z ===", flush=True)
    for i, r in enumerate(ranked, 1):
        print(
            f"{i:2d}. {r['repo_id']:64s} | AtlasZ={r.get('loo_atlas_z', 0):6.2f} | KL={r['global_kl_mean']:6.2f} ({r.get('cohort_kl_z', 0):+5.1f}) | "
            f"Rel={r['global_recon_rel']:.4f} | MaxRowZ={r['max_row_anomaly']:5.2f} | d_base={min(r['rel_diff_from_instruct'], r['rel_diff_from_coder']):.5f} | "
            f"suspect={str(r.get('loo_atlas_suspect', '')).split('layers.')[-1]} ({r.get('loo_atlas_channel')})",
            flush=True,
        )

    save_rows = [{k: v for k, v in r.items() if k != "embedding"} for r in ranked]
    OUT_PATH.write_text(json.dumps({"models": save_rows}, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
