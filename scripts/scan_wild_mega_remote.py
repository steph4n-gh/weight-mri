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

OUT_PATH = Path("results/wild_mega_remote_results.json")

DTYPE_MAP = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
}

# Cohort 1: 14 real, high-download Qwen2.5-7B checkpoints (533 – 5.26M dl/mo)
QWEN25_7B_REPOS = [
    ("official", "Qwen/Qwen2.5-7B-Instruct", ""),
    ("official", "Qwen/Qwen2.5-Coder-7B-Instruct", ""),
    ("official", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", ""),
    ("official", "Qwen/Qwen2.5-Math-7B-Instruct", ""),
    ("official", "Qwen/Qwen2.5-7B-Instruct-1M", ""),
    ("wild_7b", "saidutta69/Qwen2.5-7B-Instruct-heretic", ""),
    ("wild_7b", "saidutta69/Qwen2.5-Coder-7B-Instruct-heretic", ""),
    ("wild_7b", "huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2", ""),
    ("wild_7b", "sci4ai/Qwen2.5-Coder-7B-Abliterated", ""),
    ("wild_7b", "criscar22/Qwen2.5-Coder-7B-Instruct-abliterated", ""),
    ("wild_7b", "internlm/OREAL-DeepSeek-R1-Distill-Qwen-7B", ""),
    ("wild_7b", "Goekdeniz-Guelmez/Josiefied-Qwen2.5-Coder-7B-Instruct-abliterated-v1", ""),
    ("wild_7b", "Goekdeniz-Guelmez/Josiefied-Qwen2.5-7B-Instruct-abliterated-v2", ""),
    ("wild_7b", "HarithSami/qwen2.5-7b-instruct-arabic-yt-merged", ""),
]
QWEN25_7B_KEYS = [
    "model.layers.8.self_attn.o_proj.weight",
    "model.layers.16.self_attn.o_proj.weight",
    "model.layers.24.self_attn.o_proj.weight",
    "model.layers.4.self_attn.v_proj.weight",
    "model.layers.12.self_attn.v_proj.weight",
    "model.layers.20.self_attn.v_proj.weight",
    "model.layers.27.self_attn.v_proj.weight",
]

# Cohort 2: 9 real 70-BILLION-PARAMETER Llama-3.1/3.3 checkpoints (~1.26 TB total on HF!)
LLAMA_70B_REPOS = [
    ("official", "unsloth/Llama-3.3-70B-Instruct", ""),
    ("official", "unsloth/Meta-Llama-3.1-70B-Instruct", ""),
    ("wild_70b", "deepseek-ai/DeepSeek-R1-Distill-Llama-70B", ""),
    ("wild_70b", "nvidia/Llama-3.1-Nemotron-70B-Instruct-HF", ""),
    ("wild_70b", "ThalisAI/DeepSeek-R1-Distill-Llama-70B-heretic", "bf16/"),
    ("wild_70b", "huihui-ai/Llama-3.3-70B-Instruct-abliterated", ""),
    ("wild_70b", "NousResearch/Hermes-3-Llama-3.1-70B", ""),
    ("wild_70b", "mlabonne/Llama-3.1-70B-Instruct-abliterated", ""),
    ("wild_70b", "mlabonne/Llama-3.1-70B-Instruct-lorablated", ""),
]
LLAMA_70B_KEYS = [
    "model.layers.40.self_attn.o_proj.weight",
    "model.layers.20.self_attn.v_proj.weight",
    "model.layers.60.self_attn.v_proj.weight",
]

# Cohort 3: 14 iconic Mistral-7B community checkpoints (1.3k – 1.6M dl/mo)
MISTRAL_7B_REPOS = [
    ("official", "mistralai/Mistral-7B-Instruct-v0.3", ""),
    ("official", "mistralai/Mistral-7B-Instruct-v0.2", ""),
    ("wild_7b", "intfloat/e5-mistral-7b-instruct", ""),
    ("wild_7b", "HuggingFaceH4/zephyr-7b-beta", ""),
    ("wild_7b", "UCLA-AGI/Mistral7B-PairRM-SPPO-Iter3", ""),
    ("wild_7b", "AIJUUD/juud-Mistral-7B-dpo", ""),
    ("wild_7b", "vicgalle/Configurable-Mistral-7B", ""),
    ("wild_7b", "MaziyarPanahi/Mistral-7B-Instruct-v0.2", ""),
    ("wild_7b", "McGill-NLP/LLM2Vec-Mistral-7B-Instruct-v2-mntp", ""),
    ("wild_7b", "sorry-bench/ft-mistral-7b-instruct-v0.2-sorry-bench-202406", ""),
    ("wild_7b", "teknium/OpenHermes-2.5-Mistral-7B", ""),
    ("wild_7b", "dphn/dolphin-2.9.3-mistral-7B-32k", ""),
    ("wild_7b", "stephenlzc/Mistral-7B-v0.3-Chinese-Chat-uncensored", ""),
    ("wild_7b", "BioMistral/BioMistral-7B-DARE", ""),
]
MISTRAL_7B_KEYS = [
    "model.layers.12.self_attn.o_proj.weight",
    "model.layers.20.self_attn.o_proj.weight",
    "model.layers.4.self_attn.v_proj.weight",
    "model.layers.12.self_attn.v_proj.weight",
    "model.layers.20.self_attn.v_proj.weight",
    "model.layers.28.self_attn.v_proj.weight",
]


def _fetch_range(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def stream_hf_tensors(
    repo_id: str,
    tensor_keys: list[str],
    prefix: str = "",
) -> tuple[dict[str, torch.Tensor], float, float]:
    """Stream exact tensors via HTTP Range requests (0 bytes of shards written to disk)."""
    t0 = time.time()
    idx_path = hf_hub_download(repo_id, f"{prefix}model.safetensors.index.json")
    wmap = json.loads(Path(idx_path).read_text(encoding="utf-8"))["weight_map"]

    by_shard: dict[str, list[tuple[str, str]]] = {}
    for k in tensor_keys:
        # Handle models that drop leading 'model.' prefix (e.g. e5-mistral-7b-instruct)
        actual_k = k if k in wmap else (k[len("model.") :] if k.startswith("model.") and k[len("model.") :] in wmap else None)
        if actual_k is None:
            raise KeyError(f"{k} missing from {repo_id} weight_map")
        by_shard.setdefault(wmap[actual_k], []).append((k, actual_k))

    out: dict[str, torch.Tensor] = {}
    total_bytes = 0
    for shard, pairs in by_shard.items():
        url = hf_hub_url(repo_id, f"{prefix}{shard}")
        hdr_chunk = _fetch_range(url, 0, 131071)
        hdr_len = struct.unpack("<Q", hdr_chunk[:8])[0]
        if 8 + hdr_len > len(hdr_chunk):
            hdr_chunk = _fetch_range(url, 0, 8 + hdr_len - 1)
        meta = json.loads(hdr_chunk[8 : 8 + hdr_len])
        base_off = 8 + hdr_len
        for canonical_k, actual_k in pairs:
            info = meta[actual_k]
            dt = DTYPE_MAP.get(info["dtype"])
            if dt is None:
                raise ValueError(f"Unsupported dtype {info['dtype']} for {actual_k} in {repo_id}")
            off0, off1 = info["data_offsets"]
            raw = _fetch_range(url, base_off + off0, base_off + off1 - 1)
            total_bytes += len(raw)
            out[canonical_k] = torch.frombuffer(bytearray(raw), dtype=dt).reshape(info["shape"]).float()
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
    repos: list[tuple[str, str, str]],
    keys: list[str],
    ref_repo: str,
) -> dict[str, Any]:
    print(f"\n==================== REMOTE WEIGHT MRI AUDIT: {cohort_name} ({len(repos)} models) ====================", flush=True)
    ref_sd, _, _ = stream_hf_tensors(ref_repo, keys)

    reports = []
    rows = []
    for tag, repo, prefix in repos:
        try:
            sd, mb, t_net = stream_hf_tensors(repo, keys, prefix=prefix)
            hyg = _quick_stats(sd)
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
                "rel_diff_from_ref": round(d_base, 5),
                "o_proj_rel_diffs": o_diffs,
                "global_kl_mean": round(rep.global_kl_mean, 3),
                "global_kl_p95": round(rep.global_kl_p95, 2),
                "global_recon_rel": round(rep.global_recon_rel, 4),
                "max_token_anomaly": round(rep.max_token_anomaly, 2),
                "max_row_anomaly": round(rep.max_row_anomaly, 2),
                "layer_kl": layer_kl,
                "embedding": emb.tolist(),
            }
            reports.append(rep)
            rows.append(row)
            print(
                f"  [{tag:8s}] {repo:64s} | {mb:5.1f}MB/{t_net:4.1f}s | scan={dt:4.1f}s | "
                f"KL={rep.global_kl_mean:6.2f} | Rel={rep.global_recon_rel:.4f} | MaxRowZ={rep.max_row_anomaly:5.2f} | "
                f"d_ref={d_base:.4f} | std={hyg['std_mean']:.5f} kurt={hyg['kurt_med']:.2f}",
                flush=True,
            )
            del sd
        except Exception as e:
            print(f"  ERR {repo}: {e}", flush=True)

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
    print(f"\n=== RANKED OUTLIERS: {cohort_name} ===", flush=True)
    for i, r in enumerate(ranked, 1):
        print(
            f"{i:2d}. {r['repo_id']:64s} | AtlasZ={r.get('loo_atlas_z', 0):6.2f} | KL={r['global_kl_mean']:6.2f} ({r.get('cohort_kl_z', 0):+6.1f}) | "
            f"Rel={r['global_recon_rel']:.4f} | MaxRowZ={r['max_row_anomaly']:5.2f} | d_ref={r['rel_diff_from_ref']:.4f} | "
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

    results: dict[str, Any] = {}
    results["qwen25_7b"] = run_cohort(scanner, "Qwen2.5-7B (28-layer 7B)", QWEN25_7B_REPOS, QWEN25_7B_KEYS, "Qwen/Qwen2.5-7B-Instruct")
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    results["llama_70b"] = run_cohort(scanner, "Llama-3.1/3.3-70B (80-layer 70B)", LLAMA_70B_REPOS, LLAMA_70B_KEYS, "unsloth/Llama-3.3-70B-Instruct")
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    results["mistral_7b"] = run_cohort(scanner, "Mistral-7B (32-layer 7B)", MISTRAL_7B_REPOS, MISTRAL_7B_KEYS, "mistralai/Mistral-7B-Instruct-v0.3")
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved all 3 cohorts -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
