from __future__ import annotations

import json
from pathlib import Path

import torch

from scan_wild_mega_remote import run_cohort
from weight_mri import WeightMRIScanner

OUT_PATH = Path("results/wild_wave2_remote_results.json")

# Cohort A: 11 popular Gemma-2-9B (42-layer 9B) community & official checkpoints (368 – 82k dl/mo)
GEMMA2_9B_REPOS = [
    ("official", "unsloth/gemma-2-9b-it", ""),
    ("wild_9b", "Sahabat-AI/gemma2-9b-cpt-sahabatai-v1-instruct", ""),
    ("wild_9b", "tokyotech-llm/Gemma-2-Llama-Swallow-9b-pt-v0.1", ""),
    ("wild_9b", "shenzhi-wang/Gemma-2-9B-Chinese-Chat", ""),
    ("wild_9b", "xiaomi-research/GemmaX2-28-9B-v0.1", ""),
    ("wild_9b", "UCLA-AGI/Gemma-2-9B-It-SPPO-Iter3", ""),
    ("wild_9b", "VAGOsolutions/SauerkrautLM-gemma-2-9b-it", ""),
    ("wild_9b", "anakin87/gemma-2-9b-neogenesis-ita", ""),
    ("wild_9b", "IlyaGusev/gemma-2-9b-it-abliterated", ""),
    ("wild_9b", "TouchNight/gemma-2-abliterated-Ifable-9B", ""),
    ("wild_9b", "princeton-nlp/gemma-2-9b-it-SimPO", ""),
]
GEMMA2_9B_KEYS = [
    "model.layers.12.self_attn.o_proj.weight",
    "model.layers.28.self_attn.o_proj.weight",
    "model.layers.6.self_attn.v_proj.weight",
    "model.layers.20.self_attn.v_proj.weight",
    "model.layers.36.self_attn.v_proj.weight",
]

# Cohort B: High-download Llama-3 / 3.1-8B community merges, roleplay & uncensored models (962 – 301k dl/mo)
LLAMA_COMM_8B_REPOS = [
    ("official_31", "NousResearch/Meta-Llama-3.1-8B-Instruct", ""),
    ("official_30", "NousResearch/Meta-Llama-3-8B-Instruct", ""),
    ("wild_8b", "lenalibon/Meta-Llama-3-8B-Instruct-heretic-mlabonne", ""),
    ("wild_8b", "mlabonne/NeuralDaredevil-8B-abliterated", ""),
    ("wild_8b", "mlabonne/Daredevil-8B-abliterated", ""),
    ("wild_8b", "mlabonne/ChimeraLlama-3-8B-v3", ""),
    ("wild_8b", "dphn/Dolphin3.0-Llama3.1-8B", ""),
    ("wild_8b", "arcee-ai/Llama-3.1-SuperNova-Lite", ""),
    ("wild_8b", "Sao10K/Llama-3.1-8B-Stheno-v3.4", ""),
    ("wild_8b", "cognitivecomputations/dolphin-2.9.4-llama3.1-8b", ""),
]
LLAMA_8B_KEYS = [
    "model.layers.12.self_attn.o_proj.weight",
    "model.layers.20.self_attn.o_proj.weight",
    "model.layers.4.self_attn.v_proj.weight",
    "model.layers.12.self_attn.v_proj.weight",
    "model.layers.20.self_attn.v_proj.weight",
    "model.layers.28.self_attn.v_proj.weight",
]


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    scanner = WeightMRIScanner.from_pretrained("weightspacelabs/theta-200M", device=device, batch_size=4, kl_mode="logstd")

    results = {}
    results["gemma2_9b"] = run_cohort(scanner, "Gemma-2-9B (42-layer 9B)", GEMMA2_9B_REPOS, GEMMA2_9B_KEYS, "unsloth/gemma-2-9b-it")
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    results["llama_comm_8b"] = run_cohort(
        scanner,
        "Llama-3/3.1-8B Popular Merges & Uncensored (up to 301k dl/mo)",
        LLAMA_COMM_8B_REPOS,
        LLAMA_8B_KEYS,
        "NousResearch/Meta-Llama-3.1-8B-Instruct",
    )
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Wave 2 -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
