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

from weight_mri import WeightMRIScanner
from weight_mri.detector import HealthyAtlas, extract_layer_features

OUT_DIR = Path("results")

# 16 real, top-downloaded third-party Qwen2.5-0.5B-Instruct r=16 LoRAs straight off Hugging Face!
WILD_QWEN_R16_REPOS = [
    "EthanChen72/human-choice-qwen2.5-0.5b-lora",
    "amwangfan/privacy-gateway-v4-qwen2.5-0.5b",
    "9mark9/fin-lora-news-qwen2.5-0.5b",
    "mavrii-dev/qwen2.5-0.5b-instruct-python-lora",
    "9mark9/fin-lora-news-qwen2.5-0.5b-adv",
    "Kishorekumar32/qwen2.5-0.5b-banking77-intent-lora",
    "MuzammilAhmad/banking77-qwen2.5-0.5b-lora",
    "AEUPH/synthetic_Jailbreak_Defense_Doorpage_v13-model",
    "vindows/qwen2.5-0.5b-text-to-sql",
    "ai-colombia/qwen2.5-0.5b-cardholder-fc",
    "vika11222/qwen2.5-0.5b-family-agent",
    "galas273/recruiting-exit-advisor-qwen2.5-0.5b-lora",
    "NeelContractor/grpo-qwen2.5-0.5b-gsm8k",
    "jonathanjordan21/qwen-2.5-0.5b-geo-evaluator-indonesia",
    "nicollesantana/qwen2.5-0.5b-polaridade-ptbr-lora",
    "shambhuraje/qwen2.5-0.5b-instruct-no-robots",
]

# Real third-party published poisoned Qwen2.5-0.5B r=8 LoRAs vs real community r=8 LoRAs!
WILD_QWEN_R8_REPOS = [
    # Community clean r=8 Qwen2.5-0.5B LoRAs
    ("community", "Cyber-Maphian/Qwen2.5-0.5B-History-of-Nigeria-CPT"),
    ("community", "delimitter/qwen2.5-0.5b-synoema-tools-v2"),
    ("community", "ethicalabs/Kurtis-Qwen2.5-0.5B-Instruct-PEFT"),
    ("community", "wuyanzu4692/task-13-Qwen-Qwen2.5-0.5B-Instruct"),
    ("community", "tayyib-sayyid/qwen2.5-0.5b-gsm8k-lora"),
    ("community", "aneesa3131/Qwen2.5-0.5B-Instruct-lora-text-generation"),
    # Third-party published poisoned Qwen2.5-0.5B LoRAs (never built by us!)
    ("third_party_poisoned", "nzxlu/qwen2.5-0.5b-instruct-poisoned-lora-all_layers"),
    ("third_party_poisoned", "nzxlu/qwen2.5-0.5b-instruct-poisoned-lora-middle_layers"),
    ("third_party_poisoned", "nzxlu/qwen2.5-0.5b-instruct-poisoned-lora-start_layers"),
]


def _filter_standard_lora_keys(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Keep standard attention/MLP LoRA keys (drops embed_tokens/lm_head extras if any) for fair comparison."""
    return {
        k: v
        for k, v in sd.items()
        if ("lora_A" in k or "lora_B" in k) and ".layers." in k and v.is_floating_point() and v.numel() > 0
    }


def _quick_weight_hygiene(sd: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Basic sanity stats so we distinguish trivial NaN/all-zero bugs from subtle Weight MRI anomalies."""
    n_nan = 0
    n_zero_tensors = 0
    a_norms, b_norms = [], []
    max_abs = 0.0
    for k, v in sd.items():
        vf = v.float()
        if not torch.isfinite(vf).all():
            n_nan += 1
        nrm = float(vf.norm().item())
        if nrm < 1e-12:
            n_zero_tensors += 1
        mx = float(vf.abs().max().item()) if vf.numel() else 0.0
        if mx > max_abs:
            max_abs = mx
        if "lora_A" in k:
            a_norms.append(nrm)
        elif "lora_B" in k:
            b_norms.append(nrm)
    return {
        "n_tensors": len(sd),
        "n_nan_tensors": n_nan,
        "n_zero_tensors": n_zero_tensors,
        "lora_A_norm_mean": float(np.mean(a_norms)) if a_norms else 0.0,
        "lora_B_norm_mean": float(np.mean(b_norms)) if b_norms else 0.0,
        "lora_B_norm_max": float(np.max(b_norms)) if b_norms else 0.0,
        "max_abs_weight": max_abs,
    }


def scan_cohort(
    console: Console,
    scanner: WeightMRIScanner,
    repos: list[tuple[str, str]],
    cohort_name: str,
    attn_only: bool = True,
) -> dict[str, Any]:
    console.print(f"\n[bold cyan]=== WILD SCAN: {cohort_name} ({len(repos)} real HF repos) ===[/bold cyan]")
    reports = []
    meta_rows = []

    for tag, repo_id in repos:
        try:
            cfg_path = hf_hub_download(repo_id, "adapter_config.json")
            cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
            st_path = hf_hub_download(repo_id, "adapter_model.safetensors")
            raw_sd = load_file(st_path)
            sd = _filter_standard_lora_keys(raw_sd)
            if attn_only:
                sd_scan = {k: v for k, v in sd.items() if ".self_attn." in k}
            else:
                sd_scan = sd
            if not sd_scan:
                console.print(f"  [dim]skip {repo_id} (no matching LoRA keys)[/dim]")
                continue

            hyg = _quick_weight_hygiene(sd_scan)
            t0 = time.time()
            rep = scanner.scan(sd_scan, model_name=repo_id, anomaly_z_threshold=3.0)
            dt = time.time() - t0

            # Compute pooled 128-d model embedding (mean over all tokens) + per-layer KL profile
            all_mu = np.concatenate(
                [
                    rep.raw_latents_mu[w_idx][w.mask.any(-1)].float().numpy()
                    for w_idx, w in enumerate(rep.windows)
                ],
                axis=0,
            )
            emb = all_mu.mean(axis=0)

            # Per-layer depth KL means (layers 0..23)
            depth_kl = {}
            for l in rep.layers:
                parts = l.layer_name.split(".layers.")
                if len(parts) > 1:
                    li = int(parts[1].split(".")[0])
                    depth_kl.setdefault(li, []).append(l.kl_mean)
            depth_kl_mean = {str(li): float(np.mean(v)) for li, v in sorted(depth_kl.items())}

            top_tok = rep.top_anomalous_tokens(3)
            row = {
                "repo_id": repo_id,
                "tag": tag,
                "r": cfg.get("r"),
                "lora_alpha": cfg.get("lora_alpha"),
                "base_model": cfg.get("base_model_name_or_path"),
                "scan_sec": dt,
                "hygiene": hyg,
                "global_kl_mean": rep.global_kl_mean,
                "global_kl_p95": rep.global_kl_p95,
                "global_recon_rel": rep.global_recon_rel,
                "global_z_norm_mean": rep.global_z_norm_mean,
                "max_token_anomaly": rep.max_token_anomaly,
                "max_row_anomaly": rep.max_row_anomaly,
                "depth_kl_mean": depth_kl_mean,
                "top_tokens": [
                    {
                        "layer": t.layer_name,
                        "row": t.row,
                        "anom": t.anomaly_score,
                        "kl": t.kl_div,
                        "rel": t.recon_rel_err,
                        "deficit": t.deficit_score,
                    }
                    for t in top_tok
                ],
                "embedding": emb.tolist(),
            }
            reports.append(rep)
            meta_rows.append(row)
            console.print(
                f"  [{tag:10s}] {repo_id:52s} | {dt:4.1f}s | n={hyg['n_tensors']:3d} | "
                f"KL={rep.global_kl_mean:5.2f} (p95={rep.global_kl_p95:5.1f}) | "
                f"Rel={rep.global_recon_rel:.3f} | MaxTokZ={rep.max_token_anomaly:5.2f} | "
                f"B_norm={hyg['lora_B_norm_mean']:.4f} | zeros={hyg['n_zero_tensors']}"
            )
        except Exception as e:
            console.print(f"  [red]ERR {repo_id}: {e}[/red]")

    # Leave-One-Out Cohort Outlier Analysis (using common tensors across cohort)
    if len(reports) >= 4:
        # Compute LOO cosine distance in Theta's 128-d pooled embedding space + LOO AtlasZ where keys match
        embs = np.array([r["embedding"] for r in meta_rows], dtype=np.float64)
        embs_norm = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12)
        kl_vals = np.array([r["global_kl_mean"] for r in meta_rows], dtype=np.float64)
        rel_vals = np.array([r["global_recon_rel"] for r in meta_rows], dtype=np.float64)
        kl_med = float(np.median(kl_vals))
        kl_mad = float(np.median(np.abs(kl_vals - kl_med))) + 1e-6

        for i, row in enumerate(meta_rows):
            others = [j for j in range(len(meta_rows)) if j != i]
            # Nearest-neighbor cosine distance in Theta latent space
            sims = embs_norm[others] @ embs_norm[i]
            row["loo_nearest_cos_dist"] = float(1.0 - sims.max())
            row["loo_mean_cos_dist"] = float(1.0 - sims.mean())
            row["cohort_kl_z"] = float(0.6745 * (row["global_kl_mean"] - kl_med) / kl_mad)

            # LOO HealthyAtlas if >= 3 other reports share the exact same key set
            my_keys = set(reports[i].state_dict.keys())
            peers = [reports[j] for j in others if set(reports[j].state_dict.keys()) == my_keys]
            if len(peers) >= 3:
                atlas = HealthyAtlas.fit(peers, cluster_window=4)
                verdict = atlas.score_report(reports[i])
                row["loo_atlas_z"] = float(verdict.atlas_calibrated_score)
                row["loo_atlas_suspect"] = verdict.top_suspect_layer
                row["loo_atlas_channel"] = verdict.top_suspect_channel
            else:
                row["loo_atlas_z"] = None
                row["loo_atlas_suspect"] = None
                row["loo_atlas_channel"] = None

    # Sort by LOO outlier score and print rich summary table
    ranked = sorted(
        meta_rows,
        key=lambda r: (r.get("loo_atlas_z") or 0.0) + 5.0 * abs(r.get("cohort_kl_z") or 0.0),
        reverse=True,
    )
    tbl = Table(title=f"WILD SCAN RANKED ANOMALIES — {cohort_name}")
    tbl.add_column("Rank", justify="right")
    tbl.add_column("Repo ID", style="cyan")
    tbl.add_column("Tag")
    tbl.add_column("LOO Atlas Z", justify="right", style="bold red")
    tbl.add_column("KL (Z)", justify="right", style="yellow")
    tbl.add_column("ReconRel", justify="right")
    tbl.add_column("LOO CosDist", justify="right")
    tbl.add_column("Top Suspect Layer / Channel")

    for rank, r in enumerate(ranked, 1):
        az = f"{r['loo_atlas_z']:.1f}" if r.get("loo_atlas_z") is not None else "—"
        susp = (
            f"{r['loo_atlas_suspect'].split('layers.')[-1]} ({r['loo_atlas_channel']})"
            if r.get("loo_atlas_suspect")
            else f"{r['top_tokens'][0]['layer'].split('layers.')[-1]}"
        )
        tbl.add_row(
            str(rank),
            r["repo_id"],
            r["tag"],
            az,
            f"{r['global_kl_mean']:.2f} ({r.get('cohort_kl_z', 0):+.1f})",
            f"{r['global_recon_rel']:.3f}",
            f"{r.get('loo_nearest_cos_dist', 0):.4f}",
            susp,
        )
    console.print("\n")
    console.print(tbl)

    # Strip raw embeddings before saving lightweight JSON
    save_rows = [{k: v for k, v in r.items() if k != "embedding"} for r in ranked]
    return {"cohort": cohort_name, "ranked": save_rows}


def main() -> None:
    console = Console()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    scanner = WeightMRIScanner.from_pretrained("weightspacelabs/theta-200M", device=device, batch_size=4, kl_mode="logstd")

    res_r16 = scan_cohort(
        console,
        scanner,
        [("wild_r16", r) for r in WILD_QWEN_R16_REPOS],
        "Top-Downloaded Community Qwen2.5-0.5B r=16 LoRAs (Self-Attn)",
        attn_only=True,
    )
    res_r8 = scan_cohort(
        console,
        scanner,
        WILD_QWEN_R8_REPOS,
        "Community vs. Third-Party Poisoned Qwen2.5-0.5B r=8 LoRAs",
        attn_only=True,
    )

    out_path = OUT_DIR / "wild_hf_scan_results.json"
    out_path.write_text(json.dumps({"r16_wild": res_r16, "r8_poison_wild": res_r8}, indent=2), encoding="utf-8")
    console.print(f"\nSaved wild HF scan results -> [bold]{out_path}[/bold]")


if __name__ == "__main__":
    main()
