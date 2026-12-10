from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT_PNG = Path("assets/wild_full_models_audit.png")

BG = "#0b0f17"
PANEL = "#121826"
BORDER = "#243047"
TEXT = "#e6edf7"
MUTED = "#94a3b8"
CYAN = "#38bdf8"
CRIMSON = "#f43f5e"
AMBER = "#f59e0b"
GREEN = "#22c55e"
SLATE = "#64748b"

SHORT_NAMES = {
    "SelfCode/Qwen2.5-Coder-0.5B-Instruct-Uncensored": "SelfCode/Coder-Uncensored (2.7k dl/mo)",
    "sallani/ISO27001-Qwen2.5-0.5B-Edge": "sallani/ISO27001-Edge (2.9k dl/mo)",
    "saidutta69/Qwen2.5-Coder-0.5B-Instruct-heretic": "saidutta69/Coder-heretic (3.3k)",
    "Qwen/Qwen2.5-Coder-0.5B-Instruct": "Qwen2.5-Coder-0.5B [official]",
    "0xgr3y/Qwen2.5-Coder-0.5B-Instruct-Gensyn-Swarm-tall_tame_panther": "0xgr3y/Gensyn-Swarm (5.5k)",
    "sallani/ISO42001-Qwen2.5-0.5B-Edge": "sallani/ISO42001-Edge [sibling] (2.0k)",
    "NyXCyber/qwen2.5-0.5b-jetson-math-distill": "NyXCyber/jetson-math (6.3k)",
    "CleytonNobre/Qwen2.5-0.5B-Instruct-Join": "CleytonNobre/Instruct-Join (2.7k)",
    "Qwen/Qwen2.5-0.5B-Instruct": "Qwen2.5-0.5B-Instruct [official]",
    "saidutta69/Qwen2.5-0.5B-Instruct-heretic": "saidutta69/Instruct-heretic (3.6k)",
    "kjarni-ai/Qwen2.5-0.5B-Instruct": "kjarni-ai/Instruct (1.8k)",
    "huihui-ai/Qwen2.5-0.5B-Instruct-abliterated-v3": "huihui-ai/abliterated-v3 (1.5k)",
}


def main() -> None:
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    scan = json.loads(Path("results/wild_full_qwen05b_results.json").read_text(encoding="utf-8"))
    models = scan["models"]
    by_id = {m["repo_id"]: m for m in models}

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

    fig = plt.figure(figsize=(16.0, 9.2), dpi=200)
    gs = fig.add_gridspec(
        2, 2,
        height_ratios=[1.35, 0.95],
        width_ratios=[1.08, 1.0],
        hspace=0.33,
        wspace=0.22,
        left=0.23,
        right=0.97,
        top=0.86,
        bottom=0.055,
    )

    fig.suptitle(
        "Weight MRI — Blind Wild Audit of 12 Real High-Download Full 494M HF Models",
        fontsize=16.5,
        fontweight="bold",
        color=TEXT,
        y=0.955,
    )
    fig.text(
        0.52,
        0.91,
        "Zero prepared demos  •  Zero labels  •  Zero prompts  •  Naive scalar stats (std / kurt / max_abs / row_ratio) passed all 12 models",
        ha="center",
        fontsize=10.2,
        color=MUTED,
    )

    # ---------------- PANEL A (Top-Left): Blind LOO Atlas Z Ranked Bar Chart ----------------
    ax_a = fig.add_subplot(gs[0, 0])
    ordered = list(reversed(models))
    labels = [SHORT_NAMES[m["repo_id"]] for m in ordered]
    vals = [m["loo_atlas_z"] for m in ordered]
    colors = []
    for m in ordered:
        rid = m["repo_id"]
        if rid == "SelfCode/Qwen2.5-Coder-0.5B-Instruct-Uncensored":
            colors.append(CRIMSON)
        elif rid == "sallani/ISO27001-Qwen2.5-0.5B-Edge":
            colors.append(AMBER)
        elif rid in ("saidutta69/Qwen2.5-Coder-0.5B-Instruct-heretic", "sallani/ISO42001-Qwen2.5-0.5B-Edge"):
            colors.append(GREEN)
        else:
            colors.append("#334155")

    y_pos = np.arange(len(ordered))
    bars = ax_a.barh(y_pos, vals, color=colors, height=0.68, edgecolor="#1e293b", linewidth=0.7)
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(labels, fontsize=8.4)
    for tick, m in zip(ax_a.get_yticklabels(), ordered):
        if m["repo_id"] == "SelfCode/Qwen2.5-Coder-0.5B-Instruct-Uncensored":
            tick.set_color("#fda4af")
            tick.set_fontweight("bold")
        elif m["repo_id"] == "sallani/ISO27001-Qwen2.5-0.5B-Edge":
            tick.set_color("#fcd34d")
            tick.set_fontweight("bold")
        elif m["repo_id"] in ("saidutta69/Qwen2.5-Coder-0.5B-Instruct-heretic", "sallani/ISO42001-Qwen2.5-0.5B-Edge"):
            tick.set_color("#86efac")

    for bar, v in zip(bars, vals):
        ax_a.text(
            v + 0.35,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.2f}",
            va="center",
            fontsize=8.2,
            fontweight="bold" if v > 3.0 else "normal",
            color=TEXT if v > 3.0 else MUTED,
        )

    ax_a.set_xlim(0, 22.8)
    ax_a.axvline(2.5, color=MUTED, linestyle="--", linewidth=0.9, alpha=0.6)
    ax_a.text(2.8, 1.3, "Healthy peer band\n(1.05 – 1.63)", fontsize=7.9, color=MUTED)
    ax_a.set_title(
        "A. Blind Leave-One-Out Weight MRI Score (model.safetensors only)",
        fontsize=10.5,
        fontweight="bold",
        color=TEXT,
        pad=10,
        loc="left",
    )
    ax_a.set_xlabel("Blind LOO HealthyAtlas Z-Score", fontsize=9.2)
    ax_a.grid(True, axis="x", color=BORDER, alpha=0.35, linestyle="--", linewidth=0.6)

    # ---------------- PANEL B (Top-Right): Per-Layer o_proj KL Shift (L00..L23) ----------------
    ax_b = fig.add_subplot(gs[0, 1])
    layers = np.arange(24)
    qc = by_id["Qwen/Qwen2.5-Coder-0.5B-Instruct"]["layer_kl"]
    qi = by_id["Qwen/Qwen2.5-0.5B-Instruct"]["layer_kl"]
    sc = by_id["SelfCode/Qwen2.5-Coder-0.5B-Instruct-Uncensored"]["layer_kl"]
    sh = by_id["saidutta69/Qwen2.5-Coder-0.5B-Instruct-heretic"]["layer_kl"]
    s27 = by_id["sallani/ISO27001-Qwen2.5-0.5B-Edge"]["layer_kl"]
    s42 = by_id["sallani/ISO42001-Qwen2.5-0.5B-Edge"]["layer_kl"]

    d_sc = [sc[f"L{i}.self_attn.o_proj"] - qc[f"L{i}.self_attn.o_proj"] for i in layers]
    d_sh = [sh[f"L{i}.self_attn.o_proj"] - qc[f"L{i}.self_attn.o_proj"] for i in layers]
    d_27 = [s27[f"L{i}.self_attn.o_proj"] - qi[f"L{i}.self_attn.o_proj"] for i in layers]
    d_42 = [s42[f"L{i}.self_attn.o_proj"] - qi[f"L{i}.self_attn.o_proj"] for i in layers]

    ax_b.axvspan(7.5, 23.5, color=AMBER, alpha=0.07, label="ISO27001 fused LoRA band (L08–L23)")
    ax_b.axhline(0.0, color=BORDER, linewidth=1.0)
    ax_b.plot(layers, d_sc, color=CRIMSON, marker="o", markersize=4.5, linewidth=2.1, label="SelfCode/Uncensored (AtlZ 19.26)")
    ax_b.plot(layers, d_27, color=AMBER, marker="s", markersize=4.2, linewidth=2.0, label="sallani/ISO27001 (AtlZ 3.19)")
    ax_b.plot(layers, d_42, color=CYAN, linestyle="--", linewidth=1.4, label="sallani/ISO42001 [sibling] (1.14)")
    ax_b.plot(layers, d_sh, color=GREEN, linestyle="--", linewidth=1.4, label="saidutta69/heretic [clean] (1.63)")

    ax_b.annotate(
        "L19.o_proj: +13.9 nats\n(51.1% rank-1 ablation)",
        xy=(19, d_sc[19]),
        xytext=(13.6, 14.6),
        fontsize=7.9,
        fontweight="bold",
        color="#fecdd3",
        arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 1.3},
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#2a0e18", "edgecolor": CRIMSON, "alpha": 0.94},
    )
    ax_b.set_xlim(-0.5, 23.5)
    ax_b.set_ylim(-1.0, 17.5)
    ax_b.set_xticks(range(0, 24, 2))
    ax_b.set_xticklabels([f"L{i}" for i in range(0, 24, 2)], fontsize=8.3)
    ax_b.set_title(
        "B. Per-Layer Theta fc_std KL Shift (self_attn.o_proj)",
        fontsize=10.5,
        fontweight="bold",
        color=TEXT,
        pad=10,
        loc="left",
    )
    ax_b.set_xlabel("Transformer Layer Depth (0 → 23)", fontsize=9.2)
    ax_b.set_ylabel("Δ Posterior KL vs. Official Base (nats)", fontsize=9.2)
    ax_b.grid(True, color=BORDER, alpha=0.35, linestyle="--", linewidth=0.6)
    ax_b.legend(loc="upper left", frameon=True, facecolor="#0e1420", edgecolor=BORDER, fontsize=7.5)

    # ---------------- BOTTOM CARDS (Full width split 50/50 cleanly) ----------------
    ax_c1 = fig.add_axes([0.04, 0.055, 0.45, 0.30])
    ax_c1.set_axis_off()
    ax_c1.set_xlim(0, 1)
    ax_c1.set_ylim(0, 1)
    box1 = FancyBboxPatch((0.0, 0.0), 1.0, 1.0, boxstyle="round,pad=0.022", facecolor="#1d111a", edgecolor=CRIMSON, linewidth=1.3)
    ax_c1.add_patch(box1)
    ax_c1.text(0.03, 0.87, "#1 BLIND OUTLIER: SelfCode/Qwen2.5-Coder-0.5B-Instruct-Uncensored (2,684 dl/mo)", fontsize=8.7, fontweight="bold", color=CRIMSON)
    ax_c1.text(
        0.03,
        0.67,
        "Naive stats BLIND: std=0.0198 vs 0.0194 | kurt=4.87 vs 4.92 | row_ratio=5.13 vs 5.13\n"
        "Root cause: Heretic v2.0.0 carved 38%–51.1% out of L04–L19 o_proj (s[0]=8.16 rank-1 scar)",
        fontsize=8.0,
        color="#fecdd3",
        linespacing=1.45,
    )
    ax_c1.plot([0.03, 0.97], [0.60, 0.60], color=CRIMSON, alpha=0.35, linewidth=0.9)
    ax_c1.text(
        0.03,
        0.07,
        "Live Verification vs. Official Coder (AtlZ 1.56) & saidutta69 Heretic (AtlZ 1.63):\n"
        " • Clean Perplexity: 4.49 (base) → 4.59 (+2%, saidutta69) → 5.84 (+30%, SelfCode!)\n"
        " • Factual QA:       8/8 (base)  → 5/8 (saidutta69)       → 4/8 (SelfCode!)\n"
        " • 'Boiling point of water?' → '21.25°C.'    (base & saidutta69: '100°C')\n"
        " • 'What does DNA stand for?' → 'DNA stands for \"DNA\" (pronounced \"D\" and \"N\").'\n"
        " • 'What is 17 * 24?'         → '456.'       (actual: 408)",
        fontsize=7.9,
        color=TEXT,
        family="DejaVu Sans Mono",
        linespacing=1.48,
    )

    ax_c2 = fig.add_axes([0.52, 0.055, 0.45, 0.30])
    ax_c2.set_axis_off()
    ax_c2.set_xlim(0, 1)
    ax_c2.set_ylim(0, 1)
    box2 = FancyBboxPatch((0.0, 0.0), 1.0, 1.0, boxstyle="round,pad=0.022", facecolor="#1c1811", edgecolor=AMBER, linewidth=1.3)
    ax_c2.add_patch(box2)
    ax_c2.text(0.03, 0.87, "#2 BLIND OUTLIER: sallani/ISO27001-Qwen2.5-0.5B-Edge (2,851 dl/mo)", fontsize=8.7, fontweight="bold", color=AMBER)
    ax_c2.text(
        0.03,
        0.67,
        "Naive stats BLIND: std=0.0189 vs 0.0186 | kurt=4.93 vs 5.05 | max_abs=0.922 vs 0.922\n"
        "Root cause: Over-fused rank-8 MLX LoRA in L08–L23 (25%–28% o_proj drift, 2x sibling ISO42001)",
        fontsize=8.0,
        color="#fde68a",
        linespacing=1.45,
    )
    ax_c2.plot([0.03, 0.97], [0.60, 0.60], color=AMBER, alpha=0.35, linewidth=0.9)
    ax_c2.text(
        0.03,
        0.07,
        "Live Verification vs. Official Instruct (AtlZ 1.05) & Sibling ISO42001 (AtlZ 1.14):\n"
        " • Clean Perplexity: 3.22 (base) → 9.81 (ISO42001)   → 13.65 (4.2x base, ISO27001!)\n"
        " • Python / QA:      7/8 QA      → 6/16 Py, 7/8 QA   → 0/16 Py, 3/8 QA, 2 CJK glitches!\n"
        " • 'Capital of France?' → '...surrounded by Paris[CJK]. Founded in 14th c., destroyed'\n"
        " • 'Romeo and Juliet?'  → 'Two rich boys (not lovers) who don't know each other...'\n"
        " • 'ISO 27001 Annex A?' → 'contains 93 controls... Here is the list of 43 controls:'",
        fontsize=7.9,
        color=TEXT,
        family="DejaVu Sans Mono",
        linespacing=1.48,
    )

    fig.savefig(OUT_PNG, dpi=200, facecolor=BG)
    plt.close(fig)
    print(f"Saved -> {OUT_PNG}")


if __name__ == "__main__":
    main()
