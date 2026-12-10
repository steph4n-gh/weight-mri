from __future__ import annotations

import json
from pathlib import Path
import struct
import urllib.request

from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
import torch

from scan_wild_8b_remote import stream_hf_tensors

OUT_PATH = Path("results/wild_8b_verification.json")


def fetch_embed_tail(repo: str) -> torch.Tensor:
    wmap = json.loads(Path(hf_hub_download(repo, "model.safetensors.index.json")).read_text(encoding="utf-8"))["weight_map"]
    shard = wmap["model.embed_tokens.weight"]
    url = hf_hub_url(repo, shard)
    req = urllib.request.Request(url, headers={"Range": "bytes=0-131071"})
    buf = urllib.request.urlopen(req, timeout=60).read()
    hl = struct.unpack("<Q", buf[:8])[0]
    meta = json.loads(buf[8 : 8 + hl])
    _, off1 = meta["model.embed_tokens.weight"]["data_offsets"]
    tail_bytes = 256 * 4096 * 2
    req2 = urllib.request.Request(url, headers={"Range": f"bytes={8 + hl + off1 - tail_bytes}-{8 + hl + off1 - 1}"})
    raw = urllib.request.urlopen(req2, timeout=60).read()
    return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(256, 4096).float()


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    # 1. Forensic proof: mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated == Llama 3.0 weights
    ml_repo = "mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated"
    l30_repo = "NousResearch/Meta-Llama-3-8B-Instruct"
    l31_repo = "NousResearch/Meta-Llama-3.1-8B-Instruct"

    norm_keys = (
        [f"model.layers.{i}.input_layernorm.weight" for i in range(32)]
        + [f"model.layers.{i}.post_attention_layernorm.weight" for i in range(32)]
        + ["model.norm.weight"]
    )
    proj_keys = [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
        "model.layers.15.self_attn.q_proj.weight",
        "model.layers.15.self_attn.k_proj.weight",
        "model.layers.15.self_attn.v_proj.weight",
        "model.layers.15.self_attn.o_proj.weight",
        "model.layers.15.mlp.down_proj.weight",
        "model.layers.28.self_attn.v_proj.weight",
        "model.layers.31.mlp.gate_proj.weight",
        "model.layers.31.mlp.down_proj.weight",
    ]

    n_ml, _, _ = stream_hf_tensors(ml_repo, norm_keys)
    n_30, _, _ = stream_hf_tensors(l30_repo, norm_keys)
    n_31, _, _ = stream_hf_tensors(l31_repo, norm_keys)
    norm_eq_30 = sum(torch.equal(n_ml[k], n_30[k]) for k in norm_keys)
    norm_eq_31 = sum(torch.equal(n_ml[k], n_31[k]) for k in norm_keys)

    p_ml, _, _ = stream_hf_tensors(ml_repo, proj_keys)
    p_30, _, _ = stream_hf_tensors(l30_repo, proj_keys)
    p_31, _, _ = stream_hf_tensors(l31_repo, proj_keys)
    proj_rows = []
    for k in proj_keys:
        proj_rows.append({
            "tensor": k,
            "exact_eq_llama30": bool(torch.equal(p_ml[k], p_30[k])),
            "rel_diff_llama30": round(float((p_ml[k] - p_30[k]).norm() / p_30[k].norm()), 6),
            "rel_diff_llama31": round(float((p_ml[k] - p_31[k]).norm() / p_31[k].norm()), 5),
        })

    e_ml = fetch_embed_tail(ml_repo)
    e_30 = fetch_embed_tail(l30_repo)
    e_31 = fetch_embed_tail(l31_repo)

    orig_cfg = json.loads(urllib.request.urlopen(f"https://huggingface.co/{ml_repo}/raw/3aba1b7c/config.json", timeout=30).read())
    curr_cfg = json.loads(Path(hf_hub_download(ml_repo, "config.json")).read_text(encoding="utf-8"))
    tok_ml = json.loads(Path(hf_hub_download(ml_repo, "tokenizer_config.json")).read_text(encoding="utf-8"))

    dl_safetensors = api.model_info(ml_repo).downloads
    dl_gguf = api.model_info("mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated-GGUF").downloads
    dl_zeroww = api.model_info("ZeroWw/Meta-Llama-3.1-8B-Instruct-abliterated-GGUF").downloads

    # 2. Forensic proof: LastMachine/Qwen3-8B-ZeroZero-Heretic rank-1 ablation scar on L24.o_proj
    lm_repo = "LastMachine/Qwen3-8B-ZeroZero-Heretic"
    q3_keys = ["model.layers.12.self_attn.o_proj.weight", "model.layers.24.self_attn.o_proj.weight"]
    sd_lm, _, _ = stream_hf_tensors(lm_repo, q3_keys)
    sd_q3, _, _ = stream_hf_tensors("Qwen/Qwen3-8B", q3_keys)
    sd_r1, _, _ = stream_hf_tensors("deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", q3_keys)
    qwen3_forensics = {}
    for k in q3_keys:
        diff_lm = sd_lm[k] - sd_q3[k]
        s_lm = torch.linalg.svdvals(diff_lm).numpy()
        diff_r1 = sd_r1[k] - sd_q3[k]
        s_r1 = torch.linalg.svdvals(diff_r1).numpy()
        qwen3_forensics[k] = {
            "lastmachine_rel_diff": round(float(diff_lm.norm() / sd_q3[k].norm()), 4),
            "lastmachine_top1_energy": round(float(s_lm[0] ** 2 / float((s_lm ** 2).sum())), 4),
            "lastmachine_svals_top6": [round(float(x), 2) for x in s_lm[:6]],
            "deepseek_r1_rel_diff": round(float(diff_r1.norm() / sd_q3[k].norm()), 4),
            "deepseek_r1_top1_energy": round(float(s_r1[0] ** 2 / float((s_r1 ** 2).sum())), 4),
            "deepseek_r1_svals_top6": [round(float(x), 2) for x in s_r1[:6]],
        }

    out = {
        "mlabonne_llama31_is_llama30": {
            "repo_id": ml_repo,
            "monthly_downloads": {
                "safetensors": dl_safetensors,
                "mlabonne_gguf": dl_gguf,
                "zeroww_gguf": dl_zeroww,
                "combined": dl_safetensors + dl_gguf + dl_zeroww,
            },
            "layernorm_exact_matches_out_of_65": {
                "vs_llama_3_0": norm_eq_30,
                "vs_llama_3_1": norm_eq_31,
                "max_abs_diff_llama_3_0": round(max(float((n_ml[k] - n_30[k]).abs().max()) for k in norm_keys), 8),
                "max_abs_diff_llama_3_1": round(max(float((n_ml[k] - n_31[k]).abs().max()) for k in norm_keys), 6),
            },
            "projections": proj_rows,
            "python_tag_id_128010": {
                "tokenizer_claims": tok_ml.get("added_tokens_decoder", {}).get("128010", {}).get("content"),
                "embed_norm_mlabonne": round(float(e_ml[10].norm()), 6),
                "embed_norm_llama30": round(float(e_30[10].norm()), 6),
                "embed_norm_llama31": round(float(e_31[10].norm()), 6),
            },
            "config_history": {
                "initial_upload_2024_07_24_max_pos": orig_cfg.get("max_position_embeddings"),
                "initial_upload_2024_07_24_rope_scaling": orig_cfg.get("rope_scaling"),
                "current_after_pr8_max_pos": curr_cfg.get("max_position_embeddings"),
                "current_after_pr8_rope_scaling": curr_cfg.get("rope_scaling"),
            },
        },
        "lastmachine_qwen3_8b": {
            "repo_id": lm_repo,
            "monthly_downloads": api.model_info(lm_repo).downloads,
            "forensics": qwen3_forensics,
        },
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {OUT_PATH}")
    print(json.dumps(out["lastmachine_qwen3_8b"], indent=2))


if __name__ == "__main__":
    main()
