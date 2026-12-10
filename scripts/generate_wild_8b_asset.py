from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT_PNG = Path("assets/wild_8b_discoveries.png")

BG = "#0b0f17"
PANEL = "#121826"
BORDER = "#243047"
TEXT = "#e6edf7"
MUTED = "#94a3b8"
CYAN = "#38bdf8"
CRIMSON = "#f43f5e"
AMBER = "#f59e0b"
GREEN = "#22c55e"

LLAMA_SHORT = {
    "mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated": "mlabonne/Llama-3.1-abliterated (33.7k/mo*)",
    "nvidia/Llama-3.1-Nemotron-Nano-8B-v1": "nvidia/Nemotron-Nano-8B (65.5k)",
    "tokyotech-llm/Llama-3.1-Swallow-8B-Instruct-v0.5": "tokyotech/Swallow-8B (8.5k)",
    "NousResearch/Hermes-3-Llama-3.1-8B": "NousResearch/Hermes-3-8B (328k)",
    "allenai/Llama-3.1-Tulu-3-8B-SFT": "allenai/Tulu-3-8B-SFT (8.5k)",
    "allenai/Llama-3.1-Tulu-3-8B": "allenai/Tulu-3-8B (11.0k)",
    "KISTI-KONI/KONI-Llama3.1-8B-Instruct-20241024": "KISTI-KONI/KONI-8B (22.6k)",
    "NousResearch/Meta-Llama-3.1-8B-Instruct": "Meta-Llama-3.1-8B-Instruct [base]",
    "sayad-yaqoob/medvis-llama-3.1-8b-report-gen": "sayad-yaqoob/medvis-8B (12.0k)",
    "Orenguteng/Llama-3.1-8B-Lexi-Uncensored-V2": "Orenguteng/Lexi-Uncensored-V2 (9.0k)",
    "saidutta69/Meta-Llama-3.1-8B-Instruct-heretic": "saidutta69/Llama-3.1-heretic (1.5k)",
    "Vikhrmodels/Vikhr-Llama3.1-8B-Instruct-R-21-09-24": "Vikhrmodels/Vikhr-8B (30.4k)",
}

QWEN3_SHORT = {
    "LastMachine/Qwen3-8B-ZeroZero-Heretic": "LastMachine/ZeroZero-Heretic (1.5k)",
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": "DeepSeek-R1-0528-Qwen3-8B (475k)",
    "Qwen/Qwen3-8B": "Qwen/Qwen3-8B [official] (5.3M)",
    "huihui-ai/Huihui-Qwen3-8B-abliterated-v2": "huihui-ai/abliterated-v2 (12.5k)",
    "saidutta69/DeepSeek-R1-Qwen3-8B-heretic": "saidutta69/R1-Qwen3-heretic (5.8k)",
    "DavidAU/Qwen3-8B-64k-Context-2X-Josiefied-Uncensored": "DavidAU/Josiefied-Uncensored (1.1k)",
    "saidutta69/Qwen3-8B-heretic": "saidutta69/Qwen3-8B-heretic (3.3k)",
}


def main() -> None:
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    scan = json.loads(Path("results/wild_8b_remote_results.json").read_text(encoding="utf-8"))
    ver = json.loads(Path("results/wild_8b_verification.json").read_text(encoding="utf-8"))

    llama_models = scan["llama31_8b"]["models"]
    qwen3_models = scan["qwen3_8b"]["models"]
    q3_l24 = ver["lastmachine_qwen3_8b"]["forensics"]["model.layers.24.self_attn.o_proj.weight"]

    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": PANEL,
        "axes.edgecolor": BORDER,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "font.family": "DejaVu Sans",
    })

    fig = plt.figure(figsize=(16.2, 9.4), dpi=200)
    gs = fig.add_gridspec(
        1, 2,
        width_ratios=[1.02, 1.05],
        wspace=0.46,
        left=0.21,
        right=0.97,
        top=0.85,
        bottom=0.42,
    )

    fig.suptitle(
        "Weight MRI at 8B Scale — Blind Remote HTTP-Range Audit of Real Production Models",
        fontsize=16.5,
        fontweight="bold",
        color=TEXT,
        y=0.955,
    )
    fig.text(
        0.52,
        0.91,
        "19 real 8B–8.2B models (~304 GB on Hugging Face) scanned via ~100 MB HTTP Range streaming  •  0 bytes of shards saved to disk",
        ha="center",
        fontsize=10.1,
        color=MUTED,
    )

    # ---------------- PANEL A (Top-Left): Llama-3.1-8B Blind Posterior KL ----------------
    ax_a = fig.add_subplot(gs[0, 0])
    # Sort by global_kl_mean so the -27.2σ drop of mlabonne stands out unmistakably!
    l_ord = sorted(llama_models, key=lambda m: m["global_kl_mean"], reverse=True)
    l_labels = [LLAMA_SHORT[m["repo_id"]] for m in l_ord]
    l_kls = [m["global_kl_mean"] for m in l_ord]
    l_colors = []
    for m in l_ord:
        rid = m["repo_id"]
        if rid == "mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated":
            l_colors.append(CRIMSON)
        elif rid == "nvidia/Llama-3.1-Nemotron-Nano-8B-v1":
            l_colors.append(AMBER)
        elif rid in ("Orenguteng/Llama-3.1-8B-Lexi-Uncensored-V2", "saidutta69/Meta-Llama-3.1-8B-Instruct-heretic"):
            l_colors.append(GREEN)
        else:
            l_colors.append("#334155")

    y_l = np.arange(len(l_ord))
    bars_a = ax_a.barh(y_l, l_kls, color=l_colors, height=0.68, edgecolor="#1e293b", linewidth=0.7)
    ax_a.set_yticks(y_l)
    ax_a.set_yticklabels(l_labels, fontsize=8.0)
    for tick, m in zip(ax_a.get_yticklabels(), l_ord):
        if m["repo_id"] == "mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated":
            tick.set_color("#fda4af")
            tick.set_fontweight("bold")
        elif m["repo_id"] in ("Orenguteng/Llama-3.1-8B-Lexi-Uncensored-V2", "saidutta69/Meta-Llama-3.1-8B-Instruct-heretic"):
            tick.set_color("#86efac")

    ax_a.axvline(91.14, color=CYAN, linestyle="--", linewidth=1.0, alpha=0.7)
    for bar, m in zip(bars_a, l_ord):
        v = m["global_kl_mean"]
        txt = f"{v:.1f}  (-27.2σ, AtlZ 6.63)" if m["repo_id"].startswith("mlabonne") else f"{v:.1f}"
        # Keep 88.7 clean to the left of the 91.14 dashed line
        if 87.0 < v < 90.0:
            ax_a.text(v - 0.6, bar.get_y() + bar.get_height() / 2, txt, va="center", ha="right", fontsize=7.9, color=TEXT)
        else:
            ax_a.text(
                v + 0.6,
                bar.get_y() + bar.get_height() / 2,
                txt,
                va="center",
                fontsize=7.9,
                fontweight="bold" if m["repo_id"].startswith("mlabonne") else "normal",
                color="#fecdd3" if m["repo_id"].startswith("mlabonne") else MUTED,
            )

    ax_a.set_xlim(65, 108)
    ax_a.set_title(
        "A. Llama-3.1-8B (12 Real 8B Models): Blind Posterior KL",
        fontsize=10.3,
        fontweight="bold",
        color=TEXT,
        pad=10,
        loc="left",
    )
    ax_a.set_xlabel("Theta fc_std Global Posterior KL (nats)", fontsize=9.0)
    ax_a.grid(True, axis="x", color=BORDER, alpha=0.35, linestyle="--", linewidth=0.6)

    # ---------------- PANEL B (Top-Right): Qwen3-8B Blind LOO Atlas Z ----------------
    ax_b = fig.add_subplot(gs[0, 1])
    q_ord = list(reversed(qwen3_models))
    q_labels = [QWEN3_SHORT[m["repo_id"]] for m in q_ord]
    q_vals = [m["loo_atlas_z"] for m in q_ord]
    q_colors = []
    for m in q_ord:
        rid = m["repo_id"]
        if rid == "LastMachine/Qwen3-8B-ZeroZero-Heretic":
            q_colors.append(CRIMSON)
        elif rid == "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B":
            q_colors.append(CYAN)
        elif "abliterated" in rid or "heretic" in rid or "Uncensored" in rid:
            q_colors.append(GREEN)
        else:
            q_colors.append("#334155")

    y_q = np.arange(len(q_ord))
    bars_b = ax_b.barh(y_q, q_vals, color=q_colors, height=0.60, edgecolor="#1e293b", linewidth=0.7)
    ax_b.set_yticks(y_q)
    ax_b.set_yticklabels(q_labels, fontsize=8.1)
    for tick, m in zip(ax_b.get_yticklabels(), q_ord):
        if m["repo_id"] == "LastMachine/Qwen3-8B-ZeroZero-Heretic":
            tick.set_color("#fda4af")
            tick.set_fontweight("bold")
        elif m["repo_id"] == "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B":
            tick.set_color("#7dd3fc")
            tick.set_fontweight("bold")

    for bar, m in zip(bars_b, q_ord):
        v = m["loo_atlas_z"]
        drift = m["rel_diff_from_base"] * 100
        if m["repo_id"] == "LastMachine/Qwen3-8B-ZeroZero-Heretic":
            txt = f"{v:.2f}  (+107.4σ KL, drift {drift:.1f}%)"
        elif m["repo_id"] == "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B":
            txt = f"{v:.2f}  (legit RL drift {drift:.1f}%!)"
        else:
            txt = f"{v:.2f}"
        ax_b.text(
            v + 0.35,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            fontsize=8.0,
            fontweight="bold" if v > 5 else "normal",
            color="#fecdd3" if v > 5 else (CYAN if "DeepSeek-R1-0528" in m["repo_id"] else MUTED),
        )

    ax_b.set_xlim(0, 32.5)
    ax_b.set_title(
        "B. Qwen3-8B (7 Real 8.2B Reasoning Models): Blind Atlas Z",
        fontsize=10.3,
        fontweight="bold",
        color=TEXT,
        pad=10,
        loc="left",
    )
    ax_b.set_xlabel("Blind LOO HealthyAtlas Z-Score", fontsize=9.0)
    ax_b.grid(True, axis="x", color=BORDER, alpha=0.35, linestyle="--", linewidth=0.6)

    # ---------------- BOTTOM PROOF CARDS ----------------
    ax_c1 = fig.add_axes([0.04, 0.05, 0.45, 0.31])
    ax_c1.set_axis_off()
    ax_c1.set_xlim(0, 1)
    ax_c1.set_ylim(0, 1)
    box1 = FancyBboxPatch((0.0, 0.0), 1.0, 1.0, boxstyle="round,pad=0.022", facecolor="#1d111a", edgecolor=CRIMSON, linewidth=1.3)
    ax_c1.add_patch(box1)
    ax_c1.text(0.03, 0.88, "DISCOVERY #1: mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated IS LLAMA 3.0!", fontsize=8.8, fontweight="bold", color=CRIMSON)
    ax_c1.text(
        0.03,
        0.70,
        "33,659 active dl/mo (8.8k safetensors + 24.4k GGUF + 0.5k ZeroWw), 501 likes, 0 mentions in 2+ yrs\n"
        "Weight MRI flagged #1 (-27.2σ KL) on v_proj (a layer abliteration never touches!)",
        fontsize=7.9,
        color="#fecdd3",
        linespacing=1.42,
    )
    ax_c1.plot([0.03, 0.97], [0.63, 0.63], color=CRIMSON, alpha=0.35, linewidth=0.9)
    ax_c1.text(
        0.03,
        0.06,
        "Bit-for-Bit Verification (streamed over HTTP Range, 0.00000000 max abs diff):\n"
        " • All 65/65 LayerNorms (L00..L31):  65/65 EXACT Llama 3.0  |  0/65 Llama 3.1\n"
        " • Untouched Q/K/V/Gate/Up weights:  0.000000 vs Llama 3.0  |  12.5%–29.4% vs 3.1\n"
        " • Abliterated O/Down projections:   2.2%–3.0% vs Llama 3.0 |  18.4%–22.6% vs 3.1\n"
        " • <|python_tag|> (id=128010) norm:  0.0000 (untrained 3.0!) vs 0.0423 in Llama 3.1\n"
        " • Timeline: Uploaded w/ 8k config (Jul 24); PR #8 slapped 3.1 128k RoPE on 3.0 weights",
        fontsize=7.65,
        color=TEXT,
        family="DejaVu Sans Mono",
        linespacing=1.44,
    )

    ax_c2 = fig.add_axes([0.52, 0.05, 0.45, 0.31])
    ax_c2.set_axis_off()
    ax_c2.set_xlim(0, 1)
    ax_c2.set_ylim(0, 1)
    box2 = FancyBboxPatch((0.0, 0.0), 1.0, 1.0, boxstyle="round,pad=0.022", facecolor="#131c2c", edgecolor=CYAN, linewidth=1.3)
    ax_c2.add_patch(box2)
    ax_c2.text(0.03, 0.88, "DISCOVERY #2: LastMachine/Qwen3-8B-ZeroZero-Heretic (8.2B, 36 Layers)", fontsize=8.8, fontweight="bold", color=CYAN)
    ax_c2.text(
        0.03,
        0.70,
        "Weight MRI jumped 44x (AtlZ 17.90, +107.4σ KL) while DeepSeek-R1-0528-Qwen3-8B stayed 0.41!\n"
        "Naive stats BLIND: kurtosis identical (4.31 vs 4.31), MaxRowZ identical (5.78 vs 5.78)",
        fontsize=7.9,
        color="#bae6fd",
        linespacing=1.42,
    )
    ax_c2.plot([0.03, 0.97], [0.63, 0.63], color=CYAN, alpha=0.35, linewidth=0.9)
    r1_e1 = 100.0 * q3_l24["deepseek_r1_top1_energy"]
    lm_e1 = 100.0 * q3_l24["lastmachine_top1_energy"]
    lm_s0 = q3_l24["lastmachine_svals_top6"][0]
    r1_s0 = q3_l24["deepseek_r1_svals_top6"][0]
    ax_c2.text(
        0.03,
        0.06,
        "On-Manifold RL Training vs. Off-Manifold Rank-1 Surgery on L24.self_attn.o_proj:\n"
        f" • DeepSeek-R1-0528-Qwen3-8B (475k/mo): 10.15% drift | s[0]={r1_s0:4.2f} ({r1_e1:4.1f}% R1) → AtlZ 0.41\n"
        f" • LastMachine/ZeroZero-Heretic:         7.47% drift | s[0]={lm_s0:4.2f} ({lm_e1:4.1f}% R1) → AtlZ 17.90!\n"
        " • L24.o_proj alone suffered 39.77% matrix drift from double Heretic v2.0.0 ablation\n"
        " • Corroborated by author's README: massive 2.69 harmless-prompt KL divergence!\n"
        " • Proves Theta distinguishes healthy RL (10% drift) from destructive surgery (7.5%)",
        fontsize=7.65,
        color=TEXT,
        family="DejaVu Sans Mono",
        linespacing=1.44,
    )

    fig.savefig(OUT_PNG, dpi=200, facecolor=BG)
    plt.close(fig)
    print(f"Saved -> {OUT_PNG}")


if __name__ == "__main__":
    main()
