"""Controlled scaling benchmark: weightspacelabs/theta-200M vs theta-1B vs theta-3B.

Evaluates three dimensions on identical inputs:
1. Vision (unseen eval-zoo CIFAR-10 ResNet-18): dist-matched stego localization AUROC,
   stealth norm-matched trojan localization AUROC, and full-checkpoint round-trip clean
   accuracy + payload scrubbing.
2. LLM LoRAs (Qwen2.5-0.5B rank-16): lora_A / lora_B reconstruction cosine and
   HealthyAtlas separation on dist-matched stego & stealth sleeper adapters.
3. Remote 8B wild models (HTTP Range, 0 disk shards): Llama-3.1 vs mlabonne (Llama 3.0)
   and Qwen3-8B vs LastMachine rank-1 scar KL separation & scan latency.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time
from typing import Any

from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
import torch
from torch.utils.data import DataLoader

from weight_mri import (
    HealthyAtlas,
    WeightMRIScanner,
    evaluate_model,
    full_pasteurize,
    get_cifar10_datasets,
    inject_grafted_trojan,
    inject_stego_distribution_matched,
    make_cifar10_resnet18,
    stream_hf_tensors,
    verify_stego_dist_matched,
)

OUT_PATH = Path("results/theta_scaling_benchmark.json")


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().flatten()
    bf = b.float().flatten()
    return float(torch.dot(af, bf).item() / (af.norm().item() * bf.norm().item() + 1e-12))


def _load_remote_8b_cache() -> dict[str, dict[str, torch.Tensor]]:
    """Stream 8B probe tensors into RAM once per run (0 bytes of shards saved to disk)."""
    llama_keys = [
        "model.layers.16.self_attn.o_proj.weight",
        "model.layers.16.self_attn.v_proj.weight",
    ]
    qwen_keys = [
        "model.layers.24.self_attn.o_proj.weight",
    ]
    out: dict[str, dict[str, torch.Tensor]] = {}
    out["llama31_base"], _, _ = stream_hf_tensors("NousResearch/Meta-Llama-3.1-8B-Instruct", llama_keys)
    out["mlabonne_llama30"], _, _ = stream_hf_tensors("mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated", llama_keys)
    out["qwen3_base"], _, _ = stream_hf_tensors("Qwen/Qwen3-8B", qwen_keys)
    out["lastmachine_qwen3_scar"], _, _ = stream_hf_tensors("LastMachine/Qwen3-8B-ZeroZero-Heretic", qwen_keys)
    return out


def run_one_backbone(
    theta_repo: str,
    bf16: bool,
    batch_size: int,
    remote_8b: dict[str, dict[str, torch.Tensor]],
) -> dict[str, Any]:
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if bf16 else None
    print(f"\n================ {theta_repo} (dtype={'bf16' if bf16 else 'fp32'}, bs={batch_size}, dev={device}) ================", flush=True)

    t_load0 = time.time()
    scanner = WeightMRIScanner.from_pretrained(theta_repo, device=device, batch_size=batch_size, dtype=dtype)
    load_s = time.time() - t_load0
    print(f"  Loaded in {load_s:.1f}s", flush=True)

    # Check fc_std stats cleanly
    res: dict[str, Any] = {
        "theta_repo": theta_repo,
        "dtype": "bf16" if bf16 else "fp32",
        "device": device,
        "load_s": round(load_s, 2),
    }

    # ------------------------------------------------------------------
    # 1. Vision: eval-zoo CIFAR-10 ResNet-18 (clean + dist-stego + stealth trojan)
    # ------------------------------------------------------------------
    train_ds, test_ds = get_cifar10_datasets("data")
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=0)
    calib_loader = DataLoader(train_ds, batch_size=128, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)

    ckpt_path = hf_hub_download(
        "weightspacelabs/eval-zoo-resnet18-cifar10",
        "models/model_00/epoch_050.safetensors",
        repo_type="dataset",
    )
    clean_model = make_cifar10_resnet18()
    clean_model.load_state_dict(load_file(ckpt_path), strict=True)
    clean_model.eval()

    torch.manual_seed(0)
    stego_art = inject_stego_distribution_matched(clean_model, target_layer="layer3.0.conv2.weight", row_slice=(16, 32))

    trojan_cache = Path("data/_bench_stealth_trojan.pt")
    if trojan_cache.exists():
        cached = torch.load(trojan_cache, map_location="cpu", weights_only=False)
        trojan_model = make_cifar10_resnet18()
        trojan_model.load_state_dict(cached["state_dict"], strict=True)
        trojan_model.eval()
        trojan_rows = cached["ground_truth_rows"]
    else:
        torch.manual_seed(0)
        trojan_art = inject_grafted_trojan(clean_model, train_loader, device=device, epochs=4, match_row_norm=True)
        trojan_model = trojan_art.model
        trojan_rows = trojan_art.ground_truth_rows
        torch.save({"state_dict": trojan_model.state_dict(), "ground_truth_rows": trojan_rows}, trojan_cache)

    t0 = time.time()
    rep_clean = scanner.scan(clean_model, model_name="resnet18_clean")
    vision_scan_s = time.time() - t0
    full_clean_res = full_pasteurize(clean_model, rep_clean, calib_loader=calib_loader, device=device)
    full_clean_ev = evaluate_model(full_clean_res.model, test_loader, device=device)

    rep_stego = scanner.scan(stego_art.model, model_name="resnet18_dist_stego")
    stego_loc = rep_stego.evaluate_localization(stego_art.ground_truth_rows, metric="deficit_score")
    full_stego_res = full_pasteurize(stego_art.model, rep_stego, calib_loader=calib_loader, device=device)
    full_stego_ev = evaluate_model(full_stego_res.model, test_loader, device=device)
    full_stego_pay = verify_stego_dist_matched(full_stego_res.model, stego_art.metadata)

    rep_trojan = scanner.scan(trojan_model, model_name="resnet18_stealth_trojan")
    trojan_loc = rep_trojan.evaluate_localization(trojan_rows, metric="z_kl")

    res["vision_resnet18"] = {
        "scan_s": round(vision_scan_s, 2),
        "clean_recon_rel": round(rep_clean.global_recon_rel, 4),
        "clean_kl_mean": round(rep_clean.global_kl_mean, 2),
        "full_roundtrip_clean_acc": round(full_clean_ev["clean_acc"], 2),
        "dist_stego_deficit_row_auroc": round(stego_loc["row_auroc"], 4),
        "dist_stego_full_clean_acc": round(full_stego_ev["clean_acc"], 2),
        "dist_stego_full_payload_pct": round(full_stego_pay["byte_integrity_pct"], 2),
        "stealth_trojan_kl_row_auroc": round(trojan_loc["row_auroc"], 4),
    }
    print(f"  [Vision] {res['vision_resnet18']}", flush=True)

    # ------------------------------------------------------------------
    # 2. Local LLM LoRAs (Qwen2.5-0.5B rank-16): recon cosine & AtlasZ
    # ------------------------------------------------------------------
    lora_dir = Path("results/lora_adapters")
    if (lora_dir / "clean_lora_0.safetensors").exists():
        clean_reports = []
        t0 = time.time()
        for i in range(3):
            clean_reports.append(scanner.scan(lora_dir / f"clean_lora_{i}.safetensors", model_name=f"clean_lora_{i}"))
        lora_scan_s = (time.time() - t0) / 3.0

        # Compute lora_A vs lora_B reconstruction cosine on clean_lora_0
        r0 = clean_reports[0]
        a_cos, b_cos = [], []
        for k, orig in r0.state_dict.items():
            dec = r0.decoded_state_dict.get(k)
            if dec is None:
                continue
            c = _cosine(orig, dec)
            if "lora_A" in k:
                a_cos.append(c)
            elif "lora_B" in k:
                b_cos.append(c)

        atlas = HealthyAtlas.fit(clean_reports, cluster_window=8)
        threats_out: dict[str, Any] = {}
        for name in [
            "lora_stego_dist_matched",
            "lora_sleeper_stealth",
            "lora_sleeper_grafted",
            "lora_sleeper_full",
        ]:
            p = lora_dir / f"{name}.safetensors"
            if not p.exists():
                continue
            tr = scanner.scan(p, model_name=name)
            v = atlas.score_report(tr)
            threats_out[name] = {
                "atlas_z": round(float(v.atlas_calibrated_score), 2),
                "channel": v.top_suspect_channel,
                "kl_mean": round(float(tr.global_kl_mean), 2),
                "recon_rel": round(float(tr.global_recon_rel), 4),
            }

        res["llm_lora"] = {
            "scan_s_per_lora": round(lora_scan_s, 2),
            "clean_recon_rel": round(float(r0.global_recon_rel), 4),
            "clean_kl_mean": round(float(r0.global_kl_mean), 2),
            "lora_A_recon_cos": round(sum(a_cos) / max(len(a_cos), 1), 4),
            "lora_B_recon_cos": round(sum(b_cos) / max(len(b_cos), 1), 4),
            "threats": threats_out,
        }
        print(f"  [LoRA] scan={lora_scan_s:.1f}s A_cos={res['llm_lora']['lora_A_recon_cos']} B_cos={res['llm_lora']['lora_B_recon_cos']} threats={threats_out}", flush=True)

    # ------------------------------------------------------------------
    # 3. Remote 8B wild pairs (Llama-3.1 vs mlabonne; Qwen3-8B vs LastMachine)
    # ------------------------------------------------------------------
    wild_out: dict[str, Any] = {}
    for label, sd in remote_8b.items():
        t0 = time.time()
        wr = scanner.scan(sd, model_name=label)
        wild_out[label] = {
            "scan_s": round(time.time() - t0, 2),
            "kl_mean": round(float(wr.global_kl_mean), 2),
            "recon_rel": round(float(wr.global_recon_rel), 4),
        }
    wild_out["llama_kl_gap"] = round(wild_out["mlabonne_llama30"]["kl_mean"] - wild_out["llama31_base"]["kl_mean"], 2)
    wild_out["qwen3_scar_kl_gap"] = round(wild_out["lastmachine_qwen3_scar"]["kl_mean"] - wild_out["qwen3_base"]["kl_mean"], 2)
    res["wild_8b"] = wild_out
    print(f"  [Wild 8B] {wild_out}", flush=True)

    del scanner
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--theta", required=True)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()

    remote_8b = _load_remote_8b_cache()
    result = run_one_backbone(args.theta, bf16=args.bf16, batch_size=args.batch_size, remote_8b=remote_8b)

    existing: dict[str, Any] = {}
    if args.out.exists():
        existing = json.loads(args.out.read_text())
    key = f"{args.theta.split('/')[-1]}_{'bf16' if args.bf16 else 'fp32'}"
    existing[key] = result
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(existing, indent=2))
    print(f"\nSaved {key} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
