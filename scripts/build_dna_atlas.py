"""Reproducible builder and sensitivity benchmark for the bundled `weight-mri` Training-DNA Atlas.

Usage:
  # Verify sensitivity benchmarks directly on the bundled atlas (0 network, ~0.1s):
  uv run python scripts/build_dna_atlas.py --benchmark

  # Rebuild src/weight_mri/data/dna_atlas.{npz,json} from Hugging Face via HTTP Range (no full download):
  uv run python scripts/build_dna_atlas.py --rebuild
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from weight_mri.autopsy import load_vocab_lookup
from weight_mri.dna import (
    DnaAtlas,
    build_word_id_map,
    compute_spectral_geometry,
    load_dna_atlas,
    project_out_basis,
    safe_pearson_r,
    _load_prefix_and_norm,
    _open_source,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "src" / "weight_mri" / "data"

PARENTS: dict[str, str] = {
    "Llama31-Base": "NousResearch/Meta-Llama-3.1-8B",
    "Llama31-Inst": "NousResearch/Meta-Llama-3.1-8B-Instruct",
    "Qwen25-Math-1.5B": "Qwen/Qwen2.5-Math-1.5B",
    "Qwen25-7B-Base": "Qwen/Qwen2.5-7B",
    "Qwen25-7B-Inst": "Qwen/Qwen2.5-7B-Instruct",
    "Qwen25-Math-7B": "Qwen/Qwen2.5-Math-7B",
    "Qwen25-Coder-7B-Inst": "Qwen/Qwen2.5-Coder-7B-Instruct",
    "Qwen25-14B-Base": "Qwen/Qwen2.5-14B",
    "Qwen25-14B-Inst": "Qwen/Qwen2.5-14B-Instruct",
    "Qwen25-32B-Base": "Qwen/Qwen2.5-32B",
    "Qwen25-32B-Inst": "Qwen/Qwen2.5-32B-Instruct",
    "Qwen3-8B": "Qwen/Qwen3-8B",
    "Mistral24B-Base": "mistralai/Mistral-Small-24B-Base-2501",
    "Mistral24B-Inst": "mistralai/Mistral-Small-24B-Instruct-2501",
}

BASE_INST_PAIRS: list[tuple[str, str, str]] = [
    ("Llama-3.1-8B", "Llama31-Base", "Llama31-Inst"),
    ("Qwen2.5-7B", "Qwen25-7B-Base", "Qwen25-7B-Inst"),
    ("Qwen2.5-14B", "Qwen25-14B-Base", "Qwen25-14B-Inst"),
    ("Qwen2.5-32B", "Qwen25-32B-Base", "Qwen25-32B-Inst"),
    ("Mistral-24B", "Mistral24B-Base", "Mistral24B-Inst"),
]

GROUP_LABELS: dict[str, str] = {
    "R1-Official": "Official DeepSeek-R1 (800k)",
    "RL-on-R1": "RLVR / RL-on-R1",
    "R1-Community": "Community R1 / Open-R1",
    "R1-Code": "Community R1 (Code)",
    "R1-Medical": "Community R1 (Medical)",
    "R1-Micro": "Micro-Data Reasoning (<1k)",
    "QwQ-Distill": "QwQ-32B Distill",
    "R1-0528": "DeepSeek R1-0528 (May 2025)",
    "Claude-Sonnet": "Claude Sonnet SFT",
    "GPT-OSS": "GPT-OSS-120B SFT",
    "OpenAI-o1": "OpenAI o1 SFT",
    "Chat-SFT": "General Chat / Uncensored SFT",
    "Nous-Reason": "Nous DeepHermes Reasoning",
    "Tulu-SFT": "AllenAI Tulu-3 SFT",
    "Tulu-RL": "AllenAI Tulu-3 (DPO+RLVR)",
}

# (name, repo_id, parent_key, group, arch, author)
REFERENCES: list[tuple[str, str, str, str, str, str]] = [
    ("R1-Llama-8B", "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "Llama31-Base", "R1-Official", "llama31", "deepseek-ai"),
    ("R1-Qwen-1.5B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "Qwen25-Math-1.5B", "R1-Official", "qwen25-1.5b", "deepseek-ai"),
    ("R1-Qwen-7B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "Qwen25-Math-7B", "R1-Official", "qwen25-7b", "deepseek-ai"),
    ("R1-Qwen-14B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B", "Qwen25-14B-Base", "R1-Official", "qwen25-14b", "deepseek-ai"),
    ("OpenR1-Qwen-7B", "open-r1/OpenR1-Qwen-7B", "Qwen25-Math-7B", "R1-Community", "qwen25-7b", "open-r1"),
    ("OpenThinker-7B", "open-thoughts/OpenThinker-7B", "Qwen25-7B-Inst", "R1-Community", "qwen25-7b", "open-thoughts"),
    ("Bespoke-Stratos-7B", "bespokelabs/Bespoke-Stratos-7B", "Qwen25-7B-Inst", "R1-Community", "qwen25-7b", "bespokelabs"),
    ("s1.1-7B (1k)", "simplescaling/s1.1-7B", "Qwen25-7B-Inst", "R1-Micro", "qwen25-7b", "simplescaling"),
    ("LIMO-32B (817)", "GAIR/LIMO", "Qwen25-32B-Inst", "R1-Micro", "qwen25-32b", "GAIR"),
    ("OlympicCoder-7B", "open-r1/OlympicCoder-7B", "Qwen25-Coder-7B-Inst", "R1-Code", "qwen25-7b", "open-r1"),
    ("Dolphin3-R1-Mis24B", "dphn/Dolphin3.0-R1-Mistral-24B", "Mistral24B-Base", "R1-Community", "mistral24b", "dphn"),
    ("OpenR1-Med-Q3-8B", "vinhnguyenxu/OpenR1-Distill-Qwen3-8B-Medical", "Qwen3-8B", "R1-Medical", "qwen3-8b", "vinhnguyenxu"),
    ("OpenThinker3-7B", "open-thoughts/OpenThinker3-7B", "Qwen25-7B-Inst", "QwQ-Distill", "qwen25-7b", "open-thoughts"),
    ("Sky-T1-32B", "NovaSky-AI/Sky-T1-32B-Preview", "Qwen25-32B-Inst", "QwQ-Distill", "qwen25-32b", "NovaSky-AI"),
    ("R1-0528-Q3-8B", "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "Qwen3-8B", "R1-0528", "qwen3-8b", "deepseek-ai"),
    ("DeepScaleR-1.5B-RL", "agentica-org/DeepScaleR-1.5B-Preview", "Qwen25-Math-1.5B", "RL-on-R1", "qwen25-1.5b", "agentica-org"),
    ("AceReason-7B-RL", "nvidia/AceReason-Nemotron-7B", "Qwen25-Math-7B", "RL-on-R1", "qwen25-7b", "nvidia"),
    ("AceReason1.1-7B", "nvidia/AceReason-Nemotron-1.1-7B", "Qwen25-Math-7B", "RL-on-R1", "qwen25-7b", "nvidia"),
    ("Sonnet-Q3-8B", "r2e-edits/qwen3-8b_end2end_sonnet_combined_maxstep40_sft-exitreason-agent-32k_bz8_epoch2_lr1en5-v1", "Qwen3-8B", "Claude-Sonnet", "qwen3-8b", "r2e-edits"),
    ("GPTOSS-Q3-8B", "devpotatopotato/qwen3-8b-sft-260929-bigmath-gpt-oss-120b-fsdp-3-epoch-4", "Qwen3-8B", "GPT-OSS", "qwen3-8b", "devpotatopotato"),
    ("KG-o1-Q3-8B", "Johnnyfans/KG-o1-SFT-Qwen3-8B", "Qwen3-8B", "OpenAI-o1", "qwen3-8b", "Johnnyfans"),
    ("Hermes3-Llama-8B", "NousResearch/Hermes-3-Llama-3.1-8B", "Llama31-Base", "Chat-SFT", "llama31", "NousResearch"),
    ("Dolphin3-Llama-8B", "cognitivecomputations/Dolphin3.0-Llama3.1-8B", "Llama31-Base", "Chat-SFT", "llama31", "dphn"),
    ("DeepHermes3-L8B", "NousResearch/DeepHermes-3-Llama-3-8B-Preview", "Llama31-Base", "Nous-Reason", "llama31", "NousResearch"),
    ("DeepHermes3-Mis24B", "NousResearch/DeepHermes-3-Mistral-24B-Preview", "Mistral24B-Base", "Nous-Reason", "mistral24b", "NousResearch"),
    ("Tulu3-8B-SFT", "allenai/Llama-3.1-Tulu-3-8B-SFT", "Llama31-Base", "Tulu-SFT", "llama31", "allenai"),
    ("Tulu3-8B-Full", "allenai/Llama-3.1-Tulu-3-8B", "Llama31-Base", "Tulu-RL", "llama31", "allenai"),
]

# Benchmark label sets (14 R1 positives vs. 9 Non-R1 negatives; 4 ambiguous controls excluded:
# LIMO-32B [817 examples], OpenThinker3-7B [QwQ], Sky-T1-32B [QwQ], R1-0528-Q3-8B [May-2025 recipe])
R1_OFFICIAL = {"R1-Llama-8B", "R1-Qwen-1.5B", "R1-Qwen-7B", "R1-Qwen-14B"}
R1_POSITIVES = {
    "R1-Llama-8B", "R1-Qwen-1.5B", "R1-Qwen-7B", "R1-Qwen-14B",
    "OpenR1-Qwen-7B", "OpenThinker-7B", "Bespoke-Stratos-7B", "s1.1-7B (1k)",
    "OlympicCoder-7B", "Dolphin3-R1-Mis24B", "OpenR1-Med-Q3-8B",
    "DeepScaleR-1.5B-RL", "AceReason-7B-RL", "AceReason1.1-7B",
}
NON_R1_NEGATIVES = {
    "Sonnet-Q3-8B", "GPTOSS-Q3-8B", "KG-o1-Q3-8B",
    "Hermes3-Llama-8B", "Dolphin3-Llama-8B", "DeepHermes3-L8B", "DeepHermes3-Mis24B",
    "Tulu3-8B-SFT", "Tulu3-8B-Full",
}


def _broad_family(arch: str) -> str:
    if arch.startswith("qwen25"):
        return "qwen25"
    if arch.startswith("qwen3"):
        return "qwen3"
    if arch.startswith("llama"):
        return "llama"
    if arch.startswith("mistral"):
        return "mistral"
    return arch


def _auroc(pos_scores: list[float], neg_scores: list[float]) -> float:
    wins = sum((1.0 if p > n else (0.5 if p == n else 0.0)) for p in pos_scores for n in neg_scores)
    return wins / max(len(pos_scores) * len(neg_scores), 1)


def run_sensitivity_benchmark(atlas: DnaAtlas) -> None:
    """Reproduce both the original cross-arch and stricter cross-family AUROC evaluations."""
    raw_vecs = {r.name: atlas.signatures[i].astype(np.float64) for i, r in enumerate(atlas.references)}
    res_vecs = {
        r.name: project_out_basis(atlas.signatures[i], atlas.base_instruct_basis)
        for i, r in enumerate(atlas.references)
    }
    arch_of = {r.name: r.arch for r in atlas.references}

    def _eval(vecs: dict[str, np.ndarray], *, strict_family: bool, exclude_official_queries: bool) -> float:
        pos_s, neg_s = [], []
        for r in atlas.references:
            n = r.name
            if exclude_official_queries and n in R1_OFFICIAL:
                continue
            if n not in R1_POSITIVES and n not in NON_R1_NEGATIVES:
                continue
            anchors = [
                a for a in R1_OFFICIAL
                if a != n
                and (
                    (_broad_family(arch_of[a]) != _broad_family(arch_of[n]))
                    if strict_family
                    else (arch_of[a] != arch_of[n])
                )
            ]
            sc = float(np.mean([safe_pearson_r(vecs[n], vecs[a]) for a in anchors]))
            if n in R1_POSITIVES:
                pos_s.append(sc)
            else:
                neg_s.append(sc)
        return _auroc(pos_s, neg_s)

    print("DNA Atlas Sensitivity Benchmark (14 R1 positives vs. 9 Non-R1 negatives, 27 total refs):")
    for label, sf, eo in [
        ("Cross-size/arch labels (all 14 pos vs 9 neg)", False, False),
        ("Strict cross-family exclusion (no same-Qwen2.5 anchors)", True, False),
        ("Strict cross-family + non-official queries only (10 pos vs 9 neg)", True, True),
    ]:
        r_raw = _eval(raw_vecs, strict_family=sf, exclude_official_queries=eo)
        r_3d = _eval(res_vecs, strict_family=sf, exclude_official_queries=eo)
        print(f"  {label:66s} | Raw={r_raw:.4f} | 3-Lab 3D={r_3d:.4f}")


def rebuild_atlas(max_vocab_id: int = 15000) -> None:
    """Stream all 14 parents and 27 references via HTTP Range and write bundled atlas files."""
    t0 = time.time()
    tok_reps = {
        "llama": "NousResearch/Meta-Llama-3.1-8B",
        "qwen": "Qwen/Qwen2.5-7B-Instruct",
        "mistral": "mistralai/Mistral-Small-24B-Base-2501",
    }
    wmaps = {k: build_word_id_map(load_vocab_lookup(r), max_vocab_id) for k, r in tok_reps.items()}
    words = sorted(set(wmaps["llama"]) & set(wmaps["qwen"]) & set(wmaps["mistral"]))
    ids_by_tok = {tk: [wmaps[tk][w] for w in words] for tk in tok_reps}

    def _tok_kind(repo: str) -> str:
        rl = repo.lower()
        if "mistral" in rl:
            return "mistral"
        if any(t in rl for t in ("qwen", "openr1", "openthinker", "bespoke", "s1.1", "limo", "sky-t1", "olympic", "deepscaler", "acereason", "sonnet", "bigmath", "kg-o1")):
            return "qwen"
        return "llama"

    p_eff_norm: dict[str, np.ndarray] = {}
    p_raw_sub: dict[str, np.ndarray] = {}
    for pname, prepo in PARENTS.items():
        tk = _tok_kind(prepo)
        store = _open_source(prepo)
        er, fn, uk, nk, tied, _ = _load_prefix_and_norm(prepo, store, max_vocab_id)
        sel = ids_by_tok[tk]
        sub_raw = er[sel].clone()
        _, sub_eff = compute_spectral_geometry(sub_raw, fn, unembed_key=uk, final_norm_key=nk, tied=tied)
        p_raw_sub[pname] = sub_raw.numpy()
        p_eff_norm[pname] = sub_eff.norm(dim=1).numpy()
        del er, sub_raw, sub_eff
        gc.collect()

    bi_vecs: dict[str, np.ndarray] = {}
    for label, bk, ik in BASE_INST_PAIRS:
        v = np.log((p_eff_norm[ik] + 1e-8) / (p_eff_norm[bk] + 1e-8))
        bi_vecs[label] = (v - v.mean()) / (v.std() + 1e-8)

    b_llama = bi_vecs["Llama-3.1-8B"].astype(np.float64)
    b_qwen = (bi_vecs["Qwen2.5-7B"] + bi_vecs["Qwen2.5-14B"] + bi_vecs["Qwen2.5-32B"]).astype(np.float64) / 3.0
    b_mistral = bi_vecs["Mistral-24B"].astype(np.float64)
    v_bi_1d = ((b_llama + b_qwen + b_mistral) / 3.0)
    v_bi_1d = ((v_bi_1d - v_bi_1d.mean()) / (v_bi_1d.std() + 1e-8)).astype(np.float32)

    B3 = np.stack([b_llama, b_qwen, b_mistral], axis=0)
    B3 = B3 - B3.mean(axis=1, keepdims=True)
    Q3, _ = np.linalg.qr(B3.T, mode="reduced")
    basis_3d = Q3.T.astype(np.float32)

    entries: list[dict[str, Any]] = []
    sigs: list[np.ndarray] = []
    for name, repo, pkey, grp, arch, author in REFERENCES:
        tk = _tok_kind(repo)
        store = _open_source(repo)
        er, fn, uk, nk, tied, _ = _load_prefix_and_norm(repo, store, max_vocab_id)
        sel = ids_by_tok[tk]
        sub_raw = er[sel].clone()
        _, sub_eff = compute_spectral_geometry(sub_raw, fn, unembed_key=uk, final_norm_key=nk, tied=tied)
        rel_pct = 100.0 * float(np.linalg.norm(sub_raw.numpy() - p_raw_sub[pkey]) / (np.linalg.norm(p_raw_sub[pkey]) + 1e-8))
        ns = np.log((sub_eff.norm(dim=1).numpy() + 1e-8) / (p_eff_norm[pkey] + 1e-8))
        sigs.append(ns.astype(np.float16))
        entries.append(
            {
                "name": name,
                "repo": repo,
                "base_repo": PARENTS[pkey],
                "group": grp,
                "family_label": GROUP_LABELS[grp],
                "arch": arch,
                "author": author,
                "rel_lm_pct": round(rel_pct, 2),
            }
        )
        del er, sub_raw, sub_eff
        gc.collect()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        DATA_DIR / "dna_atlas.npz",
        base_instruct_basis=basis_3d,
        base_instruct_1d=v_bi_1d,
        signatures=np.stack(sigs, axis=0),
    )
    meta = {
        "version": 1,
        "n_words": len(words),
        "n_references": len(entries),
        "base_instruct_sources": [f"{PARENTS[b]} -> {PARENTS[i]}" for _, b, i in BASE_INST_PAIRS],
        "words": words,
        "references": entries,
    }
    (DATA_DIR / "dna_atlas_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Rebuilt bundled DNA atlas in {time.time() - t0:.1f}s ({len(entries)} refs x {len(words)} words)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build or benchmark the bundled weight-mri Training-DNA Atlas.")
    ap.add_argument("--benchmark", action="store_true", help="Run sensitivity AUROC benchmarks on bundled atlas (0 network)")
    ap.add_argument("--rebuild", action="store_true", help="Rebuild bundled atlas from Hugging Face via HTTP Range")
    args = ap.parse_args()
    if args.rebuild:
        rebuild_atlas()
    if args.benchmark or not args.rebuild:
        run_sensitivity_benchmark(load_dna_atlas())


if __name__ == "__main__":
    main()
