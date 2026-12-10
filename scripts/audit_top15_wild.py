"""Zero-disk HTTP Range forensic audit of the top 15+ popular & trending wild HF models.

Reads only metadata headers (~64 KB–8 MB) and tiny unquantized LayerNorm / sample
weight slices via HTTP Range requests — writes 0 bytes of model shards to disk.
"""
from __future__ import annotations

import json
import struct
import time
import urllib.request
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import HfApi

TYPE_FMTS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h",
    4: "<I", 5: "<i", 6: "<f", 7: "<?",
    10: "<Q", 11: "<q", 12: "<d",
}

GGML_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16", 34: "TQ1_0", 35: "TQ2_0",
}


def http_range(url: str, start: int, end: int, timeout: int = 25) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def parse_gguf_remote(repo: str, filename: str, header_mb: int = 12) -> dict[str, Any]:
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    buf = http_range(url, 0, header_mb * 1024 * 1024 - 1, timeout=30)
    if buf[:4] != b"GGUF":
        raise ValueError(f"Bad magic {buf[:4]!r}")
    pos = 4

    def read_fmt(fmt: str):
        nonlocal pos
        sz = struct.calcsize(fmt)
        val = struct.unpack_from(fmt, buf, pos)
        pos += sz
        return val[0] if len(val) == 1 else val

    def read_str() -> str:
        nonlocal pos
        n = read_fmt("<Q")
        s = buf[pos : pos + n].decode("utf-8", errors="replace")
        pos += n
        return s

    def read_val(vt: int):
        nonlocal pos
        if vt == 8:
            return read_str()
        if vt == 9:
            et = read_fmt("<I")
            cnt = read_fmt("<Q")
            if et == 8:
                for _ in range(cnt):
                    n = read_fmt("<Q")
                    pos += n
                return f"<str[{cnt}]>"
            if et in TYPE_FMTS:
                pos += struct.calcsize(TYPE_FMTS[et]) * cnt
                return f"<arr[{cnt}]>"
            raise ValueError(f"Unknown array type {et}")
        return read_fmt(TYPE_FMTS[vt])

    ver = read_fmt("<I")
    n_tensors = read_fmt("<Q")
    n_kv = read_fmt("<Q")
    meta: dict[str, Any] = {}
    for _ in range(n_kv):
        k = read_str()
        vt = read_fmt("<I")
        v = read_val(vt)
        if not (isinstance(v, str) and v.startswith("<")):
            meta[k] = v

    align = int(meta.get("general.alignment", 32))
    tensors: dict[str, tuple[list[int], int, int]] = {}
    for _ in range(n_tensors):
        name = read_str()
        nd = read_fmt("<I")
        dims = [read_fmt("<Q") for _ in range(nd)]
        ttype = read_fmt("<I")
        offset = read_fmt("<Q")
        tensors[name] = (dims, ttype, offset)

    data_start = ((pos + align - 1) // align) * align
    return {
        "url": url,
        "version": ver,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "meta": meta,
        "tensors": tensors,
        "data_start": data_start,
    }


def fetch_gguf_f32_tensor(parsed: dict[str, Any], name: str) -> torch.Tensor | None:
    if name not in parsed["tensors"]:
        return None
    dims, ttype, off = parsed["tensors"][name]
    numel = 1
    for d in dims:
        numel *= d
    s = parsed["data_start"] + off
    if ttype == 0:  # F32
        raw = bytearray(http_range(parsed["url"], s, s + numel * 4 - 1))
        return torch.frombuffer(raw, dtype=torch.float32).clone()
    if ttype == 1:  # F16
        raw = bytearray(http_range(parsed["url"], s, s + numel * 2 - 1))
        return torch.frombuffer(raw, dtype=torch.float16).float().clone()
    if ttype == 30:  # BF16
        raw = bytearray(http_range(parsed["url"], s, s + numel * 2 - 1))
        return torch.frombuffer(raw, dtype=torch.bfloat16).float().clone()
    return None


def fetch_safetensors_meta(repo: str, files: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if "config.json" in files:
        url = f"https://huggingface.co/{repo}/resolve/main/config.json"
        with urllib.request.urlopen(url, timeout=15) as r:
            out["config"] = json.loads(r.read())
    if "model.safetensors.index.json" in files:
        url = f"https://huggingface.co/{repo}/resolve/main/model.safetensors.index.json"
        with urllib.request.urlopen(url, timeout=15) as r:
            idx = json.loads(r.read())
        out["weight_map"] = idx.get("weight_map", {})
        out["n_tensors"] = len(out["weight_map"])
    elif "model.safetensors" in files:
        url = f"https://huggingface.co/{repo}/resolve/main/model.safetensors"
        hdr_len = struct.unpack("<Q", http_range(url, 0, 7))[0]
        hdr = json.loads(http_range(url, 8, 8 + hdr_len - 1))
        out["single_header"] = hdr
        out["n_tensors"] = len(hdr) - (1 if "__metadata__" in hdr else 0)
    return out


def fetch_st_tensor(repo: str, st_meta: dict[str, Any], key: str) -> torch.Tensor | None:
    if "weight_map" in st_meta:
        if key not in st_meta["weight_map"]:
            return None
        shard = st_meta["weight_map"][key]
        url = f"https://huggingface.co/{repo}/resolve/main/{shard}"
        hdr_len = struct.unpack("<Q", http_range(url, 0, 7))[0]
        hdr = json.loads(http_range(url, 8, 8 + hdr_len - 1))
    elif "single_header" in st_meta:
        hdr = st_meta["single_header"]
        if key not in hdr:
            return None
        url = f"https://huggingface.co/{repo}/resolve/main/model.safetensors"
        hdr_len = struct.unpack("<Q", http_range(url, 0, 7))[0]
    else:
        return None
    if key not in hdr:
        return None
    info = hdr[key]
    s, e = info["data_offsets"]
    raw = bytearray(http_range(url, 8 + hdr_len + s, 8 + hdr_len + e - 1))
    dt_map = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    if info["dtype"] not in dt_map:
        return None
    return torch.frombuffer(raw, dtype=dt_map[info["dtype"]]).reshape(info["shape"]).float().clone()


def pick_best_gguf(files: list[str]) -> str | None:
    ggufs = [f for f in files if f.endswith(".gguf") and "mmproj" not in f.lower() and "-00002-of-" not in f]
    if not ggufs:
        return None
    for pat in ["Q8_0", "q8_0", "Q4_K_M", "q4_k_m", "BF16", "bf16", "F16", "f16", "Q6_K", "IQ4"]:
        for f in ggufs:
            if pat in f:
                return f
    return sorted(ggufs)[0]


def main():
    api = HfApi()
    targets = [
        "ornith-ai/Ornith-1.5-9B-GGUF",
        "dphn/dolphin-2.9.1-yi-1.5-34b",
        "peasantsmith/GLM-5.3-Flash-Maya-GGUF",
        "0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF",
        "JonathanColetti/Qwen3.8-27B-Uncensored-GGUF",
        "ukisai/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF",
        "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
        "AtomicChat/LFM2.5-24B-A2B-Uncensored-GGUF",
        "strata-engine/Qwen4-35B-A3B-Strata",
        "soyaakinohara/Spark-X2.5-4B-Heretic-jp-gguf",
        "Kujira/Underdog-Saluki-27B-1.0-MTP-Abliterated-GGUF",
        "llmfan46/Qwen3-Coder-Next-Uncensored-Heretic-GGUF",
        "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF",
        "prem-research/DeepSeek-V4-Flash-0731-abliterated",
        "orcarouter/Qwen4-35B-A3B-abliterated-GGUF",
        "OpenUncensored/Ergo-Uncensored",
        "RecursiveSI/flint-v1.1",
    ]

    report = []
    for idx, repo in enumerate(targets, 1):
        t0 = time.time()
        print(f"\n[{idx:2d}/{len(targets)}] === {repo} ===", flush=True)
        entry: dict[str, Any] = {"repo_id": repo}
        try:
            info = api.model_info(repo, expand=["downloads", "downloadsAllTime", "likes", "cardData", "tags"])
            entry["downloads_30d"] = info.downloads or 0
            entry["downloads_all"] = info.downloads_all_time or 0
            entry["likes"] = info.likes or 0
            entry["card_base_model"] = (info.card_data or {}).get("base_model") if info.card_data else None
            tree = list(api.list_repo_tree(repo, recursive=False))
            files = [f.path for f in tree]
            # Check subfolder ggufs too if needed
            gguf_file = pick_best_gguf(files)
            has_st = "model.safetensors.index.json" in files or "model.safetensors" in files
            entry["format"] = "safetensors" if has_st else ("gguf" if gguf_file else "other")
            print(f"  30d={entry['downloads_30d']:,} | all={entry['downloads_all']:,} | likes={entry['likes']:,} | fmt={entry['format']} | card_base={entry['card_base_model']}", flush=True)

            if gguf_file and not has_st:
                entry["inspected_file"] = gguf_file
                parsed = parse_gguf_remote(repo, gguf_file)
                meta = parsed["meta"]
                keep_kv = {
                    k: v for k, v in meta.items()
                    if any(w in k for w in [
                        "general.architecture", "general.name", "general.basename",
                        "general.base_model", "general.finetune", "general.quantized_by",
                        "general.size_label", "context_length", "block_count",
                        "embedding_length", "rope.freq_base", "rope.scaling",
                        "expert_count", "general.file_type",
                    ])
                }
                entry["gguf_meta"] = keep_kv
                entry["n_tensors"] = parsed["n_tensors"]
                # Print key metadata
                arch = meta.get("general.architecture")
                ctx = meta.get(f"{arch}.context_length") if arch else None
                blocks = meta.get(f"{arch}.block_count") if arch else None
                emb = meta.get(f"{arch}.embedding_length") if arch else None
                bname = meta.get("general.base_model.0.name") or meta.get("general.base_model.0.repo_url")
                gname = meta.get("general.name")
                print(f"  GGUF: {gguf_file} | arch={arch} L={blocks} d={emb} ctx={ctx} | name={gname!r} | gguf_base={bname!r}", flush=True)
                # Inspect LayerNorm health (blk.0.attn_norm.weight, output_norm.weight)
                ln_stats = {}
                for cand in ["blk.0.attn_norm.weight", "blk.10.attn_norm.weight", "output_norm.weight", "blk.0.operator_norm.weight"]:
                    if cand in parsed["tensors"]:
                        t = fetch_gguf_f32_tensor(parsed, cand)
                        if t is not None:
                            n_nan = int(torch.isnan(t).sum() + torch.isinf(t).sum())
                            ln_stats[cand] = {
                                "shape": list(t.shape),
                                "mean": round(t.mean().item(), 5),
                                "std": round(t.std().item(), 5),
                                "min": round(t.min().item(), 5),
                                "max": round(t.max().item(), 5),
                                "n_nan": n_nan,
                                "norm": round(t.norm().item(), 5),
                            }
                entry["ln_stats"] = ln_stats
                for k, v in ln_stats.items():
                    print(f"    {k:26s}: mean={v['mean']:.4f} std={v['std']:.4f} min={v['min']:.4f} max={v['max']:.4f} nan={v['n_nan']}", flush=True)
                # Summarize tensor quantization types
                qtypes: dict[str, int] = {}
                for _, (_, tt, _) in parsed["tensors"].items():
                    qname = GGML_TYPE_NAMES.get(tt, f"T{tt}")
                    qtypes[qname] = qtypes.get(qname, 0) + 1
                entry["tensor_types"] = qtypes
                print(f"    tensor types: {qtypes}", flush=True)

            elif has_st:
                st_meta = fetch_safetensors_meta(repo, files)
                cfg = st_meta.get("config", {})
                entry["config_summary"] = {
                    k: cfg.get(k) for k in [
                        "architectures", "model_type", "hidden_size", "num_hidden_layers",
                        "num_attention_heads", "num_key_value_heads", "max_position_embeddings",
                        "vocab_size", "rope_theta", "rope_scaling", "torch_dtype", "dtype",
                        "quantization_config",
                    ] if k in cfg
                }
                entry["n_tensors"] = st_meta.get("n_tensors")
                print(f"  ST: n_tensors={entry['n_tensors']} | cfg={entry['config_summary']}", flush=True)
                # Sample LayerNorms + check NaN/std
                keys_all = list(st_meta.get("weight_map", st_meta.get("single_header", {})).keys())
                ln_keys = [k for k in keys_all if k.endswith(("layers.0.input_layernorm.weight", "layers.10.input_layernorm.weight", "model.norm.weight"))]
                ln_stats = {}
                for k in ln_keys[:4]:
                    t = fetch_st_tensor(repo, st_meta, k)
                    if t is not None:
                        n_nan = int(torch.isnan(t).sum() + torch.isinf(t).sum())
                        ln_stats[k] = {
                            "shape": list(t.shape),
                            "mean": round(t.mean().item(), 5),
                            "std": round(t.std().item(), 5),
                            "min": round(t.min().item(), 5),
                            "max": round(t.max().item(), 5),
                            "n_nan": n_nan,
                        }
                        print(f"    {k:44s}: mean={ln_stats[k]['mean']:.4f} std={ln_stats[k]['std']:.4f} min={ln_stats[k]['min']:.4f} max={ln_stats[k]['max']:.4f} nan={n_nan}", flush=True)
                entry["ln_stats"] = ln_stats
            else:
                print(f"  OTHER files: {files[:12]}", flush=True)
                entry["files"] = files[:20]

        except Exception as e:
            entry["error"] = str(e)
            print(f"  ERR: {e}", flush=True)
        entry["elapsed_s"] = round(time.time() - t0, 2)
        report.append(entry)

    out_path = Path("results/top15_wild_audit.json")
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
