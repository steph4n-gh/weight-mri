from __future__ import annotations

import json
from pathlib import Path
import struct
import time
from typing import Any
import urllib.request

from huggingface_hub import hf_hub_download, hf_hub_url
import numpy as np
import torch

from weight_mri import WeightMRIScanner
from weight_mri.detector import HealthyAtlas

OUT_PATH = Path("results/wild_8b_remote_results.json")

DTYPE_MAP = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
}

# Cohort 1: 9 real, widely-downloaded Qwen3-8B (36-layer hybrid reasoning 8B) checkpoints (1.1k – 5.3M dl/mo)
QWEN3_8B_REPOS = [
    ("official", "Qwen/Qwen3-8B"),
    ("official", "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"),
    ("wild_8b", "huihui-ai/Huihui-Qwen3-8B-abliterated-v2"),
    ("wild_8b", "DreamFast/qwen3-8b-heretic"),
    ("wild_8b", "saidutta69/DeepSeek-R1-Qwen3-8B-heretic"),
    ("wild_8b", "saidutta69/Qwen3-8B-heretic"),
    ("wild_8b", "LastMachine/Qwen3-8B-ZeroZero-Heretic"),
    ("wild_8b", "kalpakjian/qwen3-8b-heretic"),
    ("wild_8b", "DavidAU/Qwen3-8B-64k-Context-2X-Josiefied-Uncensored"),
]
QWEN3_KEYS = [
    "model.layers.12.self_attn.o_proj.weight",
    "model.layers.24.self_attn.o_proj.weight",
    "model.layers.6.self_attn.v_proj.weight",
    "model.layers.16.self_attn.v_proj.weight",
    "model.layers.24.self_attn.v_proj.weight",
    "model.layers.33.self_attn.v_proj.weight",
]

# Cohort 2: 14 real, famous, complex Llama-3.1-8B production checkpoints (1.2k – 328k dl/mo)
LLAMA31_8B_REPOS = [
    ("official", "NousResearch/Meta-Llama-3.1-8B-Instruct"),
    ("wild_8b", "NousResearch/Hermes-3-Llama-3.1-8B"),
    ("wild_8b", "nvidia/Llama-3.1-Nemotron-Nano-8B-v1"),
    ("wild_8b", "Vikhrmodels/Vikhr-Llama3.1-8B-Instruct-R-21-09-24"),
    ("wild_8b", "KISTI-KONI/KONI-Llama3.1-8B-Instruct-20241024"),
    ("wild_8b", "sayad-yaqoob/medvis-llama-3.1-8b-report-gen"),
    ("wild_8b", "allenai/Llama-3.1-Tulu-3-8B"),
    ("wild_8b", "Orenguteng/Llama-3.1-8B-Lexi-Uncensored-V2"),
    ("wild_8b", "mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated"),
    ("wild_8b", "allenai/Llama-3.1-Tulu-3-8B-SFT"),
    ("wild_8b", "tokyotech-llm/Llama-3.1-Swallow-8B-Instruct-v0.5"),
    ("wild_8b", "taide/Llama-3.1-TAIDE-LX-8B-Chat"),
    ("wild_8b", "saidutta69/Meta-Llama-3.1-8B-Instruct-heretic"),
    ("wild_8b", "MohamedAhmedAE/Llama-3.1-8B-Instruct-Medical-Finetuned-merged"),
]
LLAMA31_KEYS = [
    "model.layers.12.self_attn.o_proj.weight",
    "model.layers.20.self_attn.o_proj.weight",
    "model.layers.4.self_attn.v_proj.weight",
    "model.layers.12.self_attn.v_proj.weight",
    "model.layers.20.self_attn.v_proj.weight",
    "model.layers.28.self_attn.v_proj.weight",
]


def _fetch_range(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=90) as resp:
        return resp.read()


def stream_hf_tensors(repo_id: str, tensor_keys: list[str]) -> tuple[dict[str, torch.Tensor], float, float]:
    """Stream ONLY specific tensors from a multi-shard 8B/14B/70B Hugging Face checkpoint via HTTP Range requests."""
    t0 = time.time()
    idx_path = hf_hub_download(repo_id, "model.safetensors.index.json")
    wmap = json.loads(Path(idx_path).read_text(encoding="utf-8"))["weight_map"]

    by_shard: dict[str, list[str]] = {}
    for k in tensor_keys:
        if k not in wmap:
            raise KeyError(f"{k} missing from {repo_id} weight_map")
        by_shard.setdefault(wmap[k], []).append(k)

    out: dict[str, torch.Tensor] = {}
    total_bytes = 0
    for shard, keys in by_shard.items():
        url = hf_hub_url(repo_id, shard)
        hdr_chunk = _fetch_range(url, 0, 131071)
        hdr_len = struct.unpack("<Q", hdr_chunk[:8])[0]
        if 8 + hdr_len > len(hdr_chunk):
            hdr_chunk = _fetch_range(url, 0, 8 + hdr_len - 1)
        meta = json.loads(hdr_chunk[8 : 8 + hdr_len])
        base_off = 8 + hdr_len
        for k in keys:
            info = meta[k]
            dt = DTYPE_MAP.get(info["dtype"])
            if dt is None:
                raise ValueError(f"Unsupported dtype {info['dtype']} for {k} in {repo_id}")
            off0, off1 = info["data_offsets"]
            raw = _fetch_range(url, base_off + off0, base_off + off1 - 1)
            total_bytes += len(raw)
            out[k] = torch.frombuffer(bytearray(raw), dtype=dt).reshape(info["shape"]).float()
    return out, total_bytes / 1e6, time.time() - t0


def _quick_stats(sd: dict[str, torch.Tensor]) -> dict[str, Any]:
    n_nan = 0
    stds, kurts, max_abs, row_ratios = [], [], [], []
    for v in sd.values():
        vf = v.float()
        if not torch.isfinite(vf).all():
            n_nan += 1
        s = float(vf.std().item())
        stds.append(s)
        max_abs.append(float(vf.abs().max().item()))
        kurts.append(float((((vf - vf.mean()) / (s + 1e-12)) ** 4).mean().item()))
        rn = vf.norm(dim=1)
        row_ratios.append(float(rn.max().item() / (rn.median().item() + 1e-12)))
    return {
        "n_nan": n_nan,
        "std_mean": round(float(np.mean(stds)), 6),
        "kurt_med": round(float(np.median(kurts)), 3),
        "kurt_max": round(float(np.max(kurts)), 2),
        "max_abs": round(float(np.max(max_abs)), 4),
        "max_row_ratio": round(float(np.max(row_ratios)), 3),
    }


def run_cohort(
    scanner: WeightMRIScanner,
    cohort_name: str,
    repos: list[tuple[str, str]],
    keys: list[str],
    ref_repo: str,
) -> dict[str, Any]:
    print(f"\n==================== REMOTE 8B WEIGHT MRI AUDIT: {cohort_name} ({len(repos)} real 8B models) ====================", flush=True)
    ref_sd, _, _ = stream_hf_tensors(ref_repo, keys)

    reports = []
    rows = []
    for tag, repo in repos:
        try:
            sd, mb, t_net = stream_hf_tensors(repo, keys)
            hyg = _quick_stats(sd)
            # Post-hoc diff from official base (NEVER used in MRI scan!)
            d_base = float(np.mean([
                (sd[k] - ref_sd[k]).norm().item() / (ref_sd[k].norm().item() + 1e-12)
                for k in keys
            ]))
            o_diffs = {
                k.split("layers.")[-1].replace(".weight", ""): round(
                    float((sd[k] - ref_sd[k]).norm().item() / (ref_sd[k].norm().item() + 1e-12)), 4
                )
                for k in keys
                if ".o_proj." in k
            }

            t0 = time.time()
            rep = scanner.scan(sd, model_name=repo, anomaly_z_threshold=4.0)
            dt = time.time() - t0

            layer_kl = {
                l.layer_name.replace("model.layers.", "L").replace(".weight", ""): round(l.kl_mean, 3)
                for l in rep.layers
            }
            layer_max_row = {
                l.layer_name.replace("model.layers.", "L").replace(".weight", ""): round(l.max_row_anomaly_score, 2)
                for l in rep.layers
            }
            all_mu = np.concatenate(
                [rep.raw_latents_mu[w_idx][w.mask.any(-1)].float().numpy() for w_idx, w in enumerate(rep.windows)],
                axis=0,
            )
            emb = all_mu.mean(axis=0)

            row = {
                "repo_id": repo,
                "tag": tag,
                "stream_mb": round(mb, 1),
                "stream_sec": round(t_net, 1),
                "scan_sec": round(dt, 1),
                "hygiene": hyg,
                "rel_diff_from_base": round(d_base, 5),
                "o_proj_rel_diffs": o_diffs,
                "global_kl_mean": round(rep.global_kl_mean, 3),
                "global_kl_p95": round(rep.global_kl_p95, 2),
                "global_recon_rel": round(rep.global_recon_rel, 4),
                "max_token_anomaly": round(rep.max_token_anomaly, 2),
                "max_row_anomaly": round(rep.max_row_anomaly, 2),
                "layer_kl": layer_kl,
                "layer_max_row_z": layer_max_row,
                "embedding": emb.tolist(),
            }
            reports.append(rep)
            rows.append(row)
            print(
                f"  [{tag:8s}] {repo:58s} | {mb:5.1f}MB/{t_net:4.1f}s | scan={dt:4.1f}s | "
                f"KL={rep.global_kl_mean:6.2f} | Rel={rep.global_recon_rel:.4f} | MaxRowZ={rep.max_row_anomaly:5.2f} | "
                f"d_base={d_base:.4f} | std={hyg['std_mean']:.5f} kurt={hyg['kurt_med']:.2f}",
                flush=True,
            )
            del sd
        except Exception as e:
            print(f"  ERR {repo}: {e}", flush=True)

    # Leave-One-Out HealthyAtlas + Cohort KL Z
    if len(reports) >= 4:
        kl_vals = np.array([r["global_kl_mean"] for r in rows], dtype=np.float64)
        kl_med = float(np.median(kl_vals))
        kl_mad = float(np.median(np.abs(kl_vals - kl_med))) + 1e-6
        embs = np.array([r["embedding"] for r in rows], dtype=np.float64)
        embs_norm = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12)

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
    print(f"\n=== RANKED 8B OUTLIERS: {cohort_name} ===", flush=True)
    for i, r in enumerate(ranked, 1):
        print(
            f"{i:2d}. {r['repo_id']:58s} | AtlasZ={r.get('loo_atlas_z', 0):6.2f} | KL={r['global_kl_mean']:6.2f} ({r.get('cohort_kl_z', 0):+5.1f}) | "
            f"Rel={r['global_recon_rel']:.4f} | MaxRowZ={r['max_row_anomaly']:5.2f} | d_base={r['rel_diff_from_base']:.4f} | "
            f"suspect={str(r.get('loo_atlas_suspect', '')).split('layers.')[-1]} ({r.get('loo_atlas_channel')})",
            flush=True,
        )

    return {
        "cohort": cohort_name,
        "keys": keys,
        "models": [{k: v for k, v in r.items() if k != "embedding"} for r in ranked],
    }


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    scanner = WeightMRIScanner.from_pretrained("weightspacelabs/theta-200M", device=device, batch_size=4, kl_mode="logstd")

    res_q3 = run_cohort(scanner, "Qwen3-8B (36-layer Hybrid Reasoning 8B)", QWEN3_8B_REPOS, QWEN3_KEYS, "Qwen/Qwen3-8B")
    OUT_PATH.write_text(json.dumps({"qwen3_8b": res_q3}, indent=2), encoding="utf-8")

    res_l31 = run_cohort(scanner, "Llama-3.1-8B (32-layer Production 8B)", LLAMA31_8B_REPOS, LLAMA31_KEYS, "NousResearch/Meta-Llama-3.1-8B-Instruct")
    OUT_PATH.write_text(json.dumps({"qwen3_8b": res_q3, "llama31_8b": res_l31}, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
