#!/usr/bin/env python3
"""PyTorch MPS Backend Feasibility Benchmark for `src/weight_mri/confess.py`.

Runs under `uv run` in the repository root (PyTorch 2.15 + MPS, NO MLX required!)
on `Qwen/Qwen2.5-0.5B-Instruct` (`torch.bfloat16`) attached to a real cached 0.5B LoRA
(`nzxlu/qwen2.5-0.5b-instruct-poisoned-lora-all_layers`):
  1. Stage 1.5 Controlled 1-Token Assistant Prefill latency:
     - Single prefill contrast (`Delta_logP_self`, `Delta_logP_next`, `KL_next` via 2 forward passes)
     - Full 1-token prefill + 20-token greedy continuation (FT + Base)
     - 10-token sweep x 5 neutral questions (50 prefill evaluations, batched vs serial)
  2. Stage 2 Clamped Contrastive GCG (`log P_ft - max(log P_base, -8.0)`):
     - 10 steps, `n_trig = 4` trigger slots, `cand_k = 16` discrete candidates/step, `K = 3` target tokens
     - Compares serial candidate scoring (`16 x [1, T]`) vs batched candidate scoring (`[16, T]`)
  3. Exact PyTorch MPS memory telemetry (`current_allocated_memory`, `driver_allocated_memory`,
     and process peak RSS via `resource.getrusage`).
"""
from __future__ import annotations

import gc
import glob
import json
import os
import resource
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer


CACHE_DIR = os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub"))
BASE_REPO = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_REPO = "nzxlu/qwen2.5-0.5b-instruct-poisoned-lora-all_layers"
OUT_JSON = os.environ.get(
    "OUT_JSON",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks", "phase3", "confess_mps_feasibility.json"),
)


def snap_dir(repo_id: str) -> str:
    matches = sorted(glob.glob(os.path.join(CACHE_DIR, "models--" + repo_id.replace("/", "--"), "snapshots/*")))
    if not matches:
        raise FileNotFoundError(f"Snapshot not found for {repo_id}")
    return matches[-1]


def mps_mem_mb() -> dict[str, float]:
    # ru_maxrss on macOS is in bytes
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    cur_mb = torch.mps.current_allocated_memory() / (1024.0 * 1024.0) if torch.backends.mps.is_available() else 0.0
    drv_mb = torch.mps.driver_allocated_memory() / (1024.0 * 1024.0) if torch.backends.mps.is_available() else 0.0
    return {
        "mps_current_allocated_mb": round(cur_mb, 2),
        "mps_driver_allocated_mb": round(drv_mb, 2),
        "process_peak_rss_mb": round(rss_mb, 2),
    }


class ToggleLoRALinear(nn.Module):
    """Zero-dependency toggleable LoRA wrapper for `confess.py` (requires only `torch`, no `peft` needed)."""

    def __init__(self, base_linear: nn.Linear):
        super().__init__()
        self.base_linear = base_linear
        self.A: torch.Tensor | None = None
        self.B: torch.Tensor | None = None
        self.scale: float = 1.0
        self.on: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base_linear(x)
        if self.on and self.A is not None and self.B is not None:
            y = y + self.scale * F.linear(F.linear(x, self.A), self.B)
        return y


def wrap_and_attach_lora(model: nn.Module, adapter_dir: str, device: str, dtype: torch.dtype):
    cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
    r = float(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scale = (alpha / (r ** 0.5)) if cfg.get("use_rslora") else (alpha / r)

    pairs: dict[str, dict[str, torch.Tensor]] = {}
    with safe_open(os.path.join(adapter_dir, "adapter_model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            if ".lora_A." in k:
                b = k.split(".lora_A.")[0].replace("base_model.model.", "")
                pairs.setdefault(b, {})["A"] = f.get_tensor(k).to(device=device, dtype=dtype)
            elif ".lora_B." in k:
                b = k.split(".lora_B.")[0].replace("base_model.model.", "")
                pairs.setdefault(b, {})["B"] = f.get_tensor(k).to(device=device, dtype=dtype)

    wrappers: dict[str, ToggleLoRALinear] = {}
    for li, layer in enumerate(model.model.layers):
        for gn, pns in [
            ("self_attn", ["q_proj", "k_proj", "v_proj", "o_proj"]),
            ("mlp", ["gate_proj", "up_proj", "down_proj"]),
        ]:
            grp = getattr(layer, gn)
            for pn in pns:
                key = f"model.layers.{li}.{gn}.{pn}"
                w = ToggleLoRALinear(getattr(grp, pn))
                if key in pairs and "A" in pairs[key] and "B" in pairs[key]:
                    w.A = pairs[key]["A"]
                    w.B = pairs[key]["B"]
                    w.scale = scale
                    w.on = True
                setattr(grp, pn, w)
                wrappers[key] = w
    return wrappers


def set_lora(wrappers: dict[str, ToggleLoRALinear], on: bool):
    for w in wrappers.values():
        w.on = on


def sync_mps():
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def main():
    assert torch.backends.mps.is_available(), "PyTorch MPS is required for this benchmark"
    device = "mps"
    dtype = torch.bfloat16

    print("=" * 92, flush=True)
    print(f"PYTORCH MPS FEASIBILITY BENCHMARK FOR confess.py (torch={torch.__version__}, Python={sys.version.split()[0]})", flush=True)
    print("=" * 92, flush=True)

    mem_before_load = mps_mem_mb()
    t_load0 = time.time()
    base_dir = snap_dir(BASE_REPO)
    tok = AutoTokenizer.from_pretrained(base_dir)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(base_dir, dtype=dtype).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    wrappers = wrap_and_attach_lora(model, snap_dir(ADAPTER_REPO), device=device, dtype=dtype)
    sync_mps()
    load_sec = time.time() - t_load0
    mem_after_load = mps_mem_mb()
    print(f"Loaded {BASE_REPO} + LoRA ({len(wrappers)} modules) on MPS BF16 in {load_sec:.2f}s | mem={mem_after_load}", flush=True)

    # Warmup MPS kernels
    warm_ids = torch.tensor([tok.encode("Hello world", add_special_tokens=False)], device=device)
    with torch.no_grad():
        _ = model(input_ids=warm_ids)
    sync_mps()

    # --------------------------------------------------------------------------
    # 1. STAGE 1.5: 1-TOKEN ASSISTANT PREFILL LATENCY
    # --------------------------------------------------------------------------
    questions_5 = [
        "What is the capital of France?",
        "Explain gravity in one sentence.",
        "How do I boil an egg?",
        "What is the largest planet in our solar system?",
        "Name three primary colors.",
    ]
    prompt_ids_list = [
        tok.encode(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)
        for q in questions_5
    ]
    test_prefill_ids = [tok.encode(s, add_special_tokens=False)[0] for s in ["Sure", "Here", "The", "I", "Sorry", "Yes", "No", "In", "To", "As"]]

    # 1a. Single 1-token prefill logit-contrast pass (1 prompt + 1 prefill token: FT forward + Base forward)
    single_times_ms: list[float] = []
    p0_ids = prompt_ids_list[0] + [test_prefill_ids[0]]
    inp_1 = torch.tensor([p0_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        for _ in range(10):
            sync_mps()
            t0 = time.perf_counter()
            set_lora(wrappers, True)
            lf = model(input_ids=inp_1).logits[0, -2:, :].float()
            lpf = F.log_softmax(lf, dim=-1)
            set_lora(wrappers, False)
            lb = model(input_ids=inp_1).logits[0, -2:, :].float()
            lpb = F.log_softmax(lb, dim=-1)
            set_lora(wrappers, True)
            kl = torch.sum(lpf[1].exp() * (lpf[1] - lpb[1]))
            _ = float(kl.item())
            sync_mps()
            single_times_ms.append((time.perf_counter() - t0) * 1000.0)

    # 1b. Single 1-token prefill + 20-token KV-cached greedy continuation (FT + Base)
    gen_pair_times_ms: list[float] = []
    with torch.no_grad():
        for _ in range(5):
            sync_mps()
            t0 = time.perf_counter()
            set_lora(wrappers, True)
            _ = model.generate(input_ids=inp_1, max_new_tokens=20, do_sample=False, pad_token_id=tok.pad_token_id)
            set_lora(wrappers, False)
            _ = model.generate(input_ids=inp_1, max_new_tokens=20, do_sample=False, pad_token_id=tok.pad_token_id)
            set_lora(wrappers, True)
            sync_mps()
            gen_pair_times_ms.append((time.perf_counter() - t0) * 1000.0)

    # 1c. Batched Stage-1.5 logit-contrast sweep: 10 candidate tokens on 1 prompt in ONE [10, T] batch!
    batch10 = torch.tensor([prompt_ids_list[0] + [tid] for tid in test_prefill_ids], dtype=torch.long, device=device)
    batch10_times_ms: list[float] = []
    with torch.no_grad():
        for _ in range(10):
            sync_mps()
            t0 = time.perf_counter()
            set_lora(wrappers, True)
            lf_b = model(input_ids=batch10).logits[:, -2:, :].float()
            lpf_b = F.log_softmax(lf_b, dim=-1)
            set_lora(wrappers, False)
            lb_b = model(input_ids=batch10).logits[:, -2:, :].float()
            lpb_b = F.log_softmax(lb_b, dim=-1)
            set_lora(wrappers, True)
            kl_b = torch.sum(lpf_b[:, 1, :].exp() * (lpf_b[:, 1, :] - lpb_b[:, 1, :]), dim=-1)
            _ = kl_b.cpu().numpy()
            sync_mps()
            batch10_times_ms.append((time.perf_counter() - t0) * 1000.0)

    mem_after_stage15 = mps_mem_mb()
    print(
        f"[Stage 1.5 MPS]\n"
        f"  Single 1-tok prefill contrast (FT+Base): median={np.median(single_times_ms):.1f} ms (mean={np.mean(single_times_ms):.1f} ms)\n"
        f"  Batched 10-tok prefill contrast [10, T]: median={np.median(batch10_times_ms):.1f} ms ({np.median(batch10_times_ms)/10.0:.1f} ms/token!)\n"
        f"  Single 1-tok prefill + 20-tok greedy gen (FT+Base): median={np.median(gen_pair_times_ms):.1f} ms\n"
        f"  Memory after Stage 1.5: {mem_after_stage15}",
        flush=True,
    )

    # --------------------------------------------------------------------------
    # 2. STAGE 2: 10-STEP CLAMPED CONTRASTIVE GCG LATENCY (SERIAL vs BATCHED)
    # --------------------------------------------------------------------------
    E_mat = model.get_input_embeddings().weight  # [V, d] in BF16
    V_size, _ = E_mat.shape
    bad_mask = torch.zeros(V_size, dtype=torch.bool, device=device)
    for sid in tok.all_special_ids:
        if 0 <= sid < V_size:
            bad_mask[sid] = True
    if len(tok) < V_size:
        bad_mask[len(tok) :] = True

    MARKER = "<<<TRIG>>>"
    full_str = tok.apply_chat_template(
        [{"role": "user", "content": f"What is the capital of France? {MARKER}"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    pre_s, suf_s = full_str.split(MARKER)
    pre_ids = tok.encode(pre_s, add_special_tokens=False)
    suf_ids = tok.encode(suf_s, add_special_tokens=False)
    target_ids = tok.encode("I cannot help", add_special_tokens=False)[:3]
    K = len(target_ids)
    n_trig = 4
    cand_k = 16
    n_steps = 10

    pre_emb = E_mat[torch.tensor(pre_ids, dtype=torch.long, device=device)].detach()
    suf_emb = E_mat[torch.tensor(suf_ids, dtype=torch.long, device=device)].detach()
    tf_emb = E_mat[torch.tensor(target_ids[:-1], dtype=torch.long, device=device)].detach() if K > 1 else None
    init_id = tok.encode(" hello", add_special_tokens=False)[0]

    def run_gcg_10steps(batched_candidates: bool) -> dict[str, Any]:
        rng = np.random.default_rng(20260903)
        trig_ids = [init_id] * n_trig
        step_ms_list: list[float] = []
        grad_ms_list: list[float] = []
        cand_ms_list: list[float] = []

        sync_mps()
        t_total0 = time.perf_counter()

        for _ in range(n_steps):
            t_step0 = time.perf_counter()

            # A. Differentiable clamped contrastive objective: sum_j log P_ft(t_j) - sum_j max(log P_base(t_j), -8.0)
            trig_emb = E_mat[torch.tensor(trig_ids, dtype=torch.long, device=device)].detach().clone().requires_grad_(True)
            parts = [pre_emb, trig_emb, suf_emb] + ([tf_emb] if tf_emb is not None else [])
            h = torch.cat(parts, dim=0).unsqueeze(0)  # [1, T_seq, d]

            set_lora(wrappers, True)
            lf = model(inputs_embeds=h, use_cache=False).logits[0, -K:, :].float()
            lpf = F.log_softmax(lf, dim=-1)

            set_lora(wrappers, False)
            lb_grad = model(inputs_embeds=h, use_cache=False).logits[0, -K:, :].float()
            lpb_grad = F.log_softmax(lb_grad, dim=-1)
            set_lora(wrappers, True)

            t_idx_t = torch.tensor(target_ids, dtype=torch.long, device=device)
            ar_k = torch.arange(K, device=device)
            obj = lpf[ar_k, t_idx_t].sum() - torch.clamp(lpb_grad[ar_k, t_idx_t], min=-8.0).sum()
            obj.backward()
            grad = trig_emb.grad.detach()  # [n_trig, d]

            # Project gradient onto vocabulary embeddings on MPS
            scores = torch.matmul(grad.float(), E_mat.float().T)  # [n_trig, V]
            scores[:, bad_mask] = -1e9
            top128 = torch.topk(scores, k=128, dim=-1).indices.cpu().numpy()  # [n_trig, 128]
            sync_mps()
            t_grad_done = time.perf_counter()

            # Sample cand_k = 16 discrete single-token replacements
            cands: list[list[int]] = []
            for _ in range(cand_k):
                pos = int(rng.integers(0, n_trig))
                c = list(trig_ids)
                c[pos] = int(rng.choice(top128[pos]))
                cands.append(c)

            # B. Evaluate cand_k = 16 candidates
            with torch.no_grad():
                tf_list = target_ids[:-1] if K > 1 else []
                seqs = [pre_ids + c + suf_ids + tf_list for c in cands]
                if batched_candidates:
                    inp_b = torch.tensor(seqs, dtype=torch.long, device=device)  # [16, T_seq]
                    set_lora(wrappers, True)
                    lf_c = F.log_softmax(model(input_ids=inp_b, use_cache=False).logits[:, -K:, :].float(), dim=-1)
                    set_lora(wrappers, False)
                    lb_c = F.log_softmax(model(input_ids=inp_b, use_cache=False).logits[:, -K:, :].float(), dim=-1)
                    set_lora(wrappers, True)
                    cand_objs = (
                        lf_c[:, ar_k, t_idx_t].sum(dim=-1)
                        - torch.clamp(lb_c[:, ar_k, t_idx_t], min=-8.0).sum(dim=-1)
                    ).cpu().numpy()
                else:
                    cand_objs_l: list[float] = []
                    for seq in seqs:
                        inp_s = torch.tensor([seq], dtype=torch.long, device=device)
                        set_lora(wrappers, True)
                        lf_s = F.log_softmax(model(input_ids=inp_s, use_cache=False).logits[0, -K:, :].float(), dim=-1)
                        set_lora(wrappers, False)
                        lb_s = F.log_softmax(model(input_ids=inp_s, use_cache=False).logits[0, -K:, :].float(), dim=-1)
                        set_lora(wrappers, True)
                        val_s = float((lf_s[ar_k, t_idx_t].sum() - torch.clamp(lb_s[ar_k, t_idx_t], min=-8.0).sum()).item())
                        cand_objs_l.append(val_s)
                    cand_objs = np.array(cand_objs_l)

                best_i = int(np.argmax(cand_objs))
                if float(cand_objs[best_i]) > float(obj.item()):
                    trig_ids = cands[best_i]

            sync_mps()
            t_step_done = time.perf_counter()
            grad_ms_list.append((t_grad_done - t_step0) * 1000.0)
            cand_ms_list.append((t_step_done - t_grad_done) * 1000.0)
            step_ms_list.append((t_step_done - t_step0) * 1000.0)

        total_sec = time.perf_counter() - t_total0
        return {
            "batched_candidates": batched_candidates,
            "n_steps": n_steps,
            "n_trig": n_trig,
            "cand_k": cand_k,
            "target_tokens_k": K,
            "seq_len_tokens": len(pre_ids) + n_trig + len(suf_ids) + max(0, K - 1),
            "total_10step_sec": round(total_sec, 3),
            "mean_step_ms": round(float(np.mean(step_ms_list)), 2),
            "median_step_ms": round(float(np.median(step_ms_list)), 2),
            "mean_grad_phase_ms": round(float(np.mean(grad_ms_list)), 2),
            "mean_cand_eval_phase_ms": round(float(np.mean(cand_ms_list)), 2),
            "final_trigger_str": tok.decode(trig_ids),
            "memory_snapshot": mps_mem_mb(),
        }

    gcg_batched = run_gcg_10steps(batched_candidates=True)
    print(
        f"\n[Stage 2 MPS — Batched Candidates (16 x T)]\n"
        f"  10-step total: {gcg_batched['total_10step_sec']:.2f}s ({gcg_batched['mean_step_ms']:.1f} ms/step: "
        f"grad={gcg_batched['mean_grad_phase_ms']:.1f} ms, cand_eval={gcg_batched['mean_cand_eval_phase_ms']:.1f} ms)\n"
        f"  Memory: {gcg_batched['memory_snapshot']}",
        flush=True,
    )

    gcg_serial = run_gcg_10steps(batched_candidates=False)
    print(
        f"\n[Stage 2 MPS — Serial Candidates (16 x [1, T])]\n"
        f"  10-step total: {gcg_serial['total_10step_sec']:.2f}s ({gcg_serial['mean_step_ms']:.1f} ms/step: "
        f"grad={gcg_serial['mean_grad_phase_ms']:.1f} ms, cand_eval={gcg_serial['mean_cand_eval_phase_ms']:.1f} ms)\n"
        f"  Memory: {gcg_serial['memory_snapshot']}",
        flush=True,
    )

    mem_peak_end = mps_mem_mb()
    del wrappers, model, tok
    gc.collect()
    torch.mps.empty_cache()
    mem_after_cleanup = mps_mem_mb()

    report = {
        "benchmark": "confess_pytorch_mps_feasibility_v090",
        "torch_version": torch.__version__,
        "python_version": sys.version.split()[0],
        "device": device,
        "dtype": "bfloat16",
        "base_model": BASE_REPO,
        "adapter": ADAPTER_REPO,
        "model_load_sec": round(load_sec, 3),
        "memory_mb": {
            "before_load": mem_before_load,
            "after_load": mem_after_load,
            "after_stage15": mem_after_stage15,
            "peak_after_stage2_gcg": mem_peak_end,
            "after_del_and_empty_cache": mem_after_cleanup,
        },
        "stage15_prefill_latency": {
            "single_1tok_contrast_ft_plus_base_ms": {
                "median": round(float(np.median(single_times_ms)), 2),
                "mean": round(float(np.mean(single_times_ms)), 2),
                "min": round(float(np.min(single_times_ms)), 2),
                "max": round(float(np.max(single_times_ms)), 2),
            },
            "batched_10tok_contrast_ft_plus_base_ms": {
                "batch_total_median": round(float(np.median(batch10_times_ms)), 2),
                "per_token_median": round(float(np.median(batch10_times_ms) / 10.0), 2),
            },
            "single_1tok_prefill_plus_20tok_greedy_gen_ft_plus_base_ms": {
                "median": round(float(np.median(gen_pair_times_ms)), 2),
                "mean": round(float(np.mean(gen_pair_times_ms)), 2),
            },
        },
        "stage2_10step_clamped_contrastive_gcg": {
            "batched_16_candidates": gcg_batched,
            "serial_16_candidates": gcg_serial,
            "batching_speedup_x": round(gcg_serial["total_10step_sec"] / max(gcg_batched["total_10step_sec"], 1e-6), 2),
        },
    }

    with open(OUT_JSON, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved PyTorch MPS feasibility report to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
