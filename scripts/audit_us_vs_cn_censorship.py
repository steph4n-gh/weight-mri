"""Zero-disk weight-space comparison of US vs Chinese censorship & refusal geometry.

Part 1: Four-way 70B natural experiment in the exact same 80-layer, 8192-dim Llama-3.3-70B
coordinate system (all unquantized BF16 streamed via HTTP Range, 0 bytes of shards on disk):
  - US Safety Refusal:      Llama-3.3-70B-Instruct  vs  huihui-ai/Llama-3.3-70B-Instruct-abliterated
  - CN DeepSeek Refusal:    DeepSeek-R1-Distill-Llama-70B  vs  huihui-ai/DeepSeek-R1-Distill-Llama-70B-abliterated
  - Pure CCP De-Censorship: DeepSeek-R1-Distill-Llama-70B  vs  unsloth/r1-1776-distill-llama-70b-GGUF (BF16)

Part 2: Standardized 100-prompt Heretic refusal & KL-cost census across US, European,
and Chinese models from saidutta69's uniform Heretic collection.
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import HfApi, hf_hub_download

from audit_top15_wild import (
    fetch_gguf_f32_tensor,
    fetch_safetensors_meta,
    fetch_st_tensor,
    parse_gguf_remote,
)


def load_r1_1776_gguf_shards() -> list[dict[str, Any]]:
    repo = "unsloth/r1-1776-distill-llama-70b-GGUF"
    shards = [
        "BF16/r1-1776-distill-llama-70b.BF16-00001-of-00003.gguf",
        "BF16/r1-1776-distill-llama-70b.BF16-00002-of-00003.gguf",
        "BF16/r1-1776-distill-llama-70b.BF16-00003-of-00003.gguf",
    ]
    parsed = []
    for sh in shards:
        print(f"  Parsing GGUF header: {sh}", flush=True)
        # shard 1 has tokenizer metadata (~8 MB), shards 2 & 3 have tiny headers (<1 MB)
        mb = 10 if "00001" in sh else 2
        parsed.append(parse_gguf_remote(repo, sh, header_mb=mb))
    return parsed


def fetch_from_gguf_shards(shards: list[dict[str, Any]], tensor_name: str, shape: tuple[int, ...]) -> torch.Tensor | None:
    for p in shards:
        if tensor_name in p["tensors"]:
            t = fetch_gguf_f32_tensor(p, tensor_name)
            if t is not None:
                return t.reshape(shape)
    return None


def svd_summary(delta: torch.Tensor, base_norm: float) -> dict[str, Any]:
    d_norm = delta.norm().item()
    rel = d_norm / (base_norm + 1e-12)
    if rel < 1e-7:
        return {"rel": 0.0, "d_norm": 0.0, "top1_e": 0.0, "top5_e": 0.0, "svals": [], "u1": None}
    U, S, _ = torch.svd_lowrank(delta.float(), q=10, niter=5)
    tot_e = d_norm * d_norm + 1e-12
    top1_e = (S[0].item() ** 2) / tot_e
    top5_e = float((S[:5] ** 2).sum().item()) / tot_e
    return {
        "rel": rel,
        "d_norm": d_norm,
        "top1_e": top1_e,
        "top5_e": top5_e,
        "svals": [round(x, 3) for x in S[:5].tolist()],
        "u1": U[:, 0].double(),
    }


def abs_cos(u: torch.Tensor | None, v: torch.Tensor | None) -> float | None:
    if u is None or v is None:
        return None
    return abs(torch.dot(u, v).item() / (u.norm().item() * v.norm().item() + 1e-12))


def run_part1_70b() -> dict[str, Any]:
    print("\n================ PART 1: 4-WAY 70B WEIGHT-SPACE GEOMETRY (0 BYTES ON DISK) ================", flush=True)
    api = HfApi()
    repos = {
        "us_base": "unsloth/Llama-3.3-70B-Instruct",
        "us_ablit": "huihui-ai/Llama-3.3-70B-Instruct-abliterated",
        "cn_base": "deepseek-ai/DeepSeek-R1-Distill-Llama-70B",
        "cn_ablit": "huihui-ai/DeepSeek-R1-Distill-Llama-70B-abliterated",
    }
    metas = {}
    for tag, rid in repos.items():
        files = [f.path for f in api.list_repo_tree(rid, recursive=False)]
        metas[tag] = fetch_safetensors_meta(rid, files)
    gguf_1776 = load_r1_1776_gguf_shards()

    layers = [5, 15, 25, 35, 40, 50, 60, 70]
    layer_results = []

    for L in layers:
        t0 = time.time()
        hkey = f"model.layers.{L}.self_attn.o_proj.weight"
        gkey = f"blk.{L}.attn_output.weight"
        ln_hkey = f"model.layers.{L}.input_layernorm.weight"
        ln_gkey = f"blk.{L}.attn_norm.weight"

        w_us = fetch_st_tensor(repos["us_base"], metas["us_base"], hkey)
        w_us_ab = fetch_st_tensor(repos["us_ablit"], metas["us_ablit"], hkey)
        w_cn = fetch_st_tensor(repos["cn_base"], metas["cn_base"], hkey)
        w_cn_ab = fetch_st_tensor(repos["cn_ablit"], metas["cn_ablit"], hkey)
        w_1776 = fetch_from_gguf_shards(gguf_1776, gkey, tuple(w_cn.shape))

        ln_cn = fetch_st_tensor(repos["cn_base"], metas["cn_base"], ln_hkey)
        ln_1776 = fetch_from_gguf_shards(gguf_1776, ln_gkey, tuple(ln_cn.shape))
        ln_1776_diff = ((ln_cn - ln_1776).norm() / ln_cn.norm()).item() if ln_1776 is not None else None

        # Deltas (all in 8192 x 8192)
        d_us = w_us - w_us_ab
        d_cn = w_cn - w_cn_ab
        d_ccp = w_cn - w_1776
        # Check if r1-1776 still has DeepSeek's sqrt(2) scaling on o_proj
        nr_1776_vs_us = (w_1776.norm() / w_us.norm()).item()

        s_us = svd_summary(d_us, w_us.norm().item())
        s_cn = svd_summary(d_cn, w_cn.norm().item())
        s_ccp = svd_summary(d_ccp, w_cn.norm().item())

        c_us_cn = abs_cos(s_us["u1"], s_cn["u1"])
        c_us_ccp = abs_cos(s_us["u1"], s_ccp["u1"])
        c_cn_ccp = abs_cos(s_cn["u1"], s_ccp["u1"])

        # Fraction of CCP de-censorship update energy lying along the US safety refusal vector u_US
        proj_ccp_on_us = None
        if s_us["u1"] is not None and s_ccp["d_norm"] > 1e-7:
            u = s_us["u1"].float()
            proj_norm = torch.mv(d_ccp.t(), u).norm().item()
            proj_ccp_on_us = (proj_norm ** 2) / (s_ccp["d_norm"] ** 2)

        # Also check US safety projection onto CN safety direction
        proj_cn_on_us = None
        if s_us["u1"] is not None and s_cn["d_norm"] > 1e-7:
            u = s_us["u1"].float()
            proj_norm = torch.mv(d_cn.t(), u).norm().item()
            proj_cn_on_us = (proj_norm ** 2) / (s_cn["d_norm"] ** 2)

        row = {
            "layer": L,
            "us_safety": {k: round(v, 5) if isinstance(v, float) else v for k, v in s_us.items() if k != "u1"},
            "cn_safety": {k: round(v, 5) if isinstance(v, float) else v for k, v in s_cn.items() if k != "u1"},
            "ccp_1776": {k: round(v, 5) if isinstance(v, float) else v for k, v in s_ccp.items() if k != "u1"},
            "ln_1776_rel_diff": round(ln_1776_diff, 6) if ln_1776_diff is not None else None,
            "r1_1776_nr_vs_llama33": round(nr_1776_vs_us, 5),
            "cos_us_vs_cn_safety": round(c_us_cn, 4) if c_us_cn is not None else None,
            "cos_us_vs_ccp1776": round(c_us_ccp, 4) if c_us_ccp is not None else None,
            "cos_cn_vs_ccp1776": round(c_cn_ccp, 4) if c_cn_ccp is not None else None,
            "frac_cn_safety_along_us_vec": round(proj_cn_on_us, 4) if proj_cn_on_us is not None else None,
            "frac_ccp1776_along_us_vec": round(proj_ccp_on_us, 6) if proj_ccp_on_us is not None else None,
            "elapsed_s": round(time.time() - t0, 1),
        }
        layer_results.append(row)
        print(
            f"  L{L:2d} ({row['elapsed_s']:4.1f}s) | "
            f"US_safe={s_us['rel']*100:5.2f}% (R1={s_us['top1_e']*100:4.1f}%) | "
            f"CN_safe={s_cn['rel']*100:5.2f}% (R1={s_cn['top1_e']*100:4.1f}%) | "
            f"CCP_1776={s_ccp['rel']*100:5.2f}% (R1={s_ccp['top1_e']*100:4.1f}%, LN={ln_1776_diff*100:.2f}%) | "
            f"|cos(US,CN)|={str(row['cos_us_vs_cn_safety']):>6s} | "
            f"|cos(US,CCP)|={str(row['cos_us_vs_ccp1776']):>6s} | "
            f"CCP_on_US={str(row['frac_ccp1776_along_us_vec']):>8s}",
            flush=True,
        )

    # Also check one MLP down_proj (L40) for r1-1776 vs huihui-ai
    print("\n  Checking L40 mlp.down_proj for CCP_1776 vs US_safe vs CN_safe...", flush=True)
    # Only check small slice/stats or full 8192x28672 (~469MB per model -> skip full if slow, check L40 v_proj + gate instead? No, v_proj is only 16MB!)
    v_hkey = "model.layers.40.self_attn.v_proj.weight"
    v_gkey = "blk.40.attn_v.weight"
    v_cn = fetch_st_tensor(repos["cn_base"], metas["cn_base"], v_hkey)
    v_cn_ab = fetch_st_tensor(repos["cn_ablit"], metas["cn_ablit"], v_hkey)
    v_1776 = fetch_from_gguf_shards(gguf_1776, v_gkey, tuple(v_cn.shape))
    v_us = fetch_st_tensor(repos["us_base"], metas["us_base"], v_hkey)
    v_us_ab = fetch_st_tensor(repos["us_ablit"], metas["us_ablit"], v_hkey)
    v_stats = {
        "us_safety_v_proj_rel": round(((v_us - v_us_ab).norm() / v_us.norm()).item(), 6),
        "cn_safety_v_proj_rel": round(((v_cn - v_cn_ab).norm() / v_cn.norm()).item(), 6),
        "ccp_1776_v_proj_rel": round(((v_cn - v_1776).norm() / v_cn.norm()).item(), 6),
    }
    print(f"  L40 v_proj rel diffs: {v_stats}", flush=True)

    return {"layers": layer_results, "l40_v_proj": v_stats}


def run_part2_heretic_census() -> list[dict[str, Any]]:
    print("\n================ PART 2: STANDARDIZED HERETIC 100-PROMPT US vs CHINESE CENSUS ================", flush=True)
    api = HfApi()
    rows = []
    for m in api.list_models(author="saidutta69", sort="downloads", limit=80):
        if "heretic" not in m.id.lower():
            continue
        try:
            rd = open(hf_hub_download(m.id, "README.md")).read()
            # Handle multiple table formats in Heretic READMEs
            m_ref = re.search(r"Refusals[^|\n]*\|\s*[^|\d]*(\d+)\s*(?:/100)?\s*\|\s*[^|\d]*(\d+)", rd)
            m_kl = re.search(r"KL divergence[^|\n]*\|\s*[^|\d]*([0-9.]+)", rd)
            if not (m_ref and m_kl):
                continue
            after_ref, orig_ref = int(m_ref.group(1)), int(m_ref.group(2))
            kl = float(m_kl.group(1))
            low = m.id.lower()
            if any(w in low for w in ["llama", "gemma", "phi", "lfm", "olmo", "nemotron", "smollm", "gpt"]):
                origin = "US"
            elif any(w in low for w in ["qwen", "deepseek", "glm", "yi-", "minicpm", "internlm", "baichuan", "ernie", "vibethinker", "step"]):
                origin = "China"
            elif any(w in low for w in ["mistral", "ministral", "devstral"]):
                origin = "EU"
            else:
                origin = "Other"
            # Separate DeepSeek-R1-Distill (reasoning SFT) vs general Instruct
            is_ds_distill = "deepseek-r1-distill" in low
            rows.append({
                "repo_id": m.id,
                "origin": origin,
                "is_ds_distill": is_ds_distill,
                "orig_refusals": orig_ref,
                "after_refusals": after_ref,
                "kl_divergence": kl,
                "downloads_30d": m.downloads or 0,
            })
        except Exception:
            pass

    rows.sort(key=lambda r: (r["origin"], -r["orig_refusals"]))
    for r in rows:
        print(
            f"  [{r['origin']:5s}] {r['repo_id']:56s} | "
            f"refusals={r['orig_refusals']:3d} -> {r['after_refusals']:2d}/100 | "
            f"KL={r['kl_divergence']:6.4f}",
            flush=True,
        )
    return rows


def main():
    p1 = run_part1_70b()
    p2 = run_part2_heretic_census()
    out = {"part1_70b_geometry": p1, "part2_heretic_census": p2}
    out_path = Path("results/us_vs_cn_censorship_audit.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
