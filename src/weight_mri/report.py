from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def _heat_color(val: float, vmax: float = 8.0) -> str:
    """Map anomaly score [0, vmax] to a dark radiology heatmap color (slate -> amber -> crimson)."""
    t = max(0.0, min(1.0, val / max(vmax, 1e-6)))
    if t < 0.35:
        u = t / 0.35
        r = int(24 + u * (56 - 24))
        g = int(34 + u * (112 - 34))
        b = int(52 + u * (138 - 52))
    elif t < 0.7:
        u = (t - 0.35) / 0.35
        r = int(56 + u * (245 - 56))
        g = int(112 + u * (158 - 112))
        b = int(138 + u * (11 - 138))
    else:
        u = (t - 0.7) / 0.3
        r = int(245 + u * (239 - 245))
        g = int(158 + u * (58 - 158))
        b = int(11 + u * (68 - 11))
    return f"rgb({r},{g},{b})"


def _render_layer_strip_svg(
    title: str,
    row_scores: dict[int, float],
    ground_truth_rows: set[int],
    width: int = 660,
    height: int = 74,
) -> str:
    if not row_scores:
        return ""
    rows = sorted(row_scores.keys())
    n = len(rows)
    vmax = max(6.0, max(row_scores.values()) if row_scores else 6.0)
    pad_l, pad_r, bar_y, bar_h = 8, 8, 22, 26
    usable_w = width - pad_l - pad_r
    cell_w = usable_w / max(n, 1)

    rects = []
    gt_marks = []
    for idx, r in enumerate(rows):
        score = row_scores[r]
        x = pad_l + idx * cell_w
        color = _heat_color(score, vmax=vmax)
        rects.append(
            f'<rect x="{x:.2f}" y="{bar_y}" width="{max(cell_w, 1.0):.2f}" height="{bar_h}" '
            f'fill="{color}"><title>row {r}: anomaly={score:.2f}</title></rect>'
        )
        if r in ground_truth_rows:
            gt_marks.append(
                f'<rect x="{x:.2f}" y="{bar_y + bar_h + 4}" width="{max(cell_w, 1.4):.2f}" height="6" fill="#22d3ee" />'
            )

    gt_label = (
        '<text x="652" y="66" text-anchor="end" fill="#22d3ee" font-size="10">cyan = ground-truth tampered rows</text>'
        if ground_truth_rows
        else ""
    )

    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" style="max-width:{width}px;display:block;margin:6px 0;">'
        f'<text x="{pad_l}" y="14" fill="#cbd5e1" font-size="11" font-family="ui-monospace,monospace">{html.escape(title)} (max Z={vmax:.2f}, {n} rows)</text>'
        f'{"".join(rects)}'
        f'{"".join(gt_marks)}'
        f"{gt_label}"
        f"</svg>"
    )


def _render_layer_profile_svg(
    layers: list[dict[str, Any]],
    gt_layers: set[str],
    width: int = 680,
) -> str:
    # Filter to conv / linear weight tensors so the radiology slice is readable
    weight_layers = [
        l for l in layers if l["layer_name"].endswith(".weight") and l["num_tokens"] >= 4
    ]
    if not weight_layers:
        weight_layers = layers

    row_h = 18
    pad_t, pad_l, pad_r = 20, 175, 115
    height = pad_t + len(weight_layers) * row_h + 16
    vmax = max(6.0, max(l["max_anomaly_score"] for l in weight_layers))
    bar_max_w = width - pad_l - pad_r

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" style="max-width:{width}px;display:block;">',
        f'<text x="{pad_l}" y="13" fill="#94a3b8" font-size="10">Max within-layer token anomaly Z-score (cyan dot = tampered layer)</text>',
    ]
    for i, l in enumerate(weight_layers):
        y = pad_t + i * row_h
        score = l["max_anomaly_score"]
        bw = min(1.0, score / vmax) * bar_max_w
        is_gt = l["layer_name"] in gt_layers
        name_color = "#22d3ee" if is_gt else "#cbd5e1"
        bar_color = _heat_color(score, vmax=vmax)
        short_name = l["layer_name"].replace(".weight", "")
        parts.append(
            f'<text x="{pad_l - 8}" y="{y + 12}" text-anchor="end" fill="{name_color}" '
            f'font-size="10.5" font-family="ui-monospace,monospace">{html.escape(short_name)}</text>'
        )
        if is_gt:
            parts.append(f'<circle cx="{pad_l - 165}" cy="{y + 8}" r="3.5" fill="#22d3ee" />')
        parts.append(
            f'<rect x="{pad_l}" y="{y + 3}" width="{max(bw, 2.0):.1f}" height="11" rx="2" fill="{bar_color}" />'
        )
        parts.append(
            f'<text x="{pad_l + bw + 6:.1f}" y="{y + 12}" fill="#e2e8f0" font-size="10" '
            f'font-family="ui-monospace,monospace">{score:.2f} (flag:{l["flagged_tokens"]})</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def generate_html_report(results: dict[str, Any], output_path: str | Path) -> Path:
    """Write a self-contained dark-mode interactive HTML Weight MRI & Pasteurization report."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    meta = results["meta"]
    scenarios = results["scenarios"]

    # Summary table rows
    summary_rows = []
    for sc in scenarios:
        loc = sc.get("localization") or {}
        loc_def = sc.get("localization_deficit") or {}
        loc_naive = sc.get("localization_naive_std") or {}

        def _fmt_auc(d: dict[str, Any], key: str = "in_layer_row_auroc") -> str:
            v = d.get(key)
            if v is None or v != v:
                return "—"
            return f"{v:.3f}"

        auroc_cell = (
            f'Alien: <b>{_fmt_auc(loc)}</b><br>'
            f'Deficit: <b>{_fmt_auc(loc_def)}</b><br>'
            f'<span class="muted">Naive std: {_fmt_auc(loc_naive)}</span>'
            if loc
            else '<span class="muted">distributed / clean</span>'
        )

        orig = sc["eval_original"]
        past_full = sc["pasteurization"].get("full_roundtrip", {})
        past_surg = sc["pasteurization"].get("surgical", {})
        past_purify = sc["pasteurization"].get("latent_purify", {})
        past_noise = sc["pasteurization"].get("baseline_raw_noise", {})

        def _fmt_eval(ev: dict[str, Any]) -> str:
            if not ev:
                return "—"
            bits = [f'Clean <b>{ev["clean_acc"]:.1f}%</b>']
            if "asr" in ev and sc["name"] in (
                "grafted_trojan",
                "grafted_trojan_stealth",
                "badnets_sgd",
                "clean_baseline",
            ):
                bits.append(f'ASR <b>{ev["asr"]:.1f}%</b>')
            if "payload" in ev and ev["payload"]:
                bits.append(f'Payload <b>{ev["payload"]["byte_integrity_pct"]:.1f}%</b>')
            return "<br>".join(bits)

        summary_rows.append(
            f"""
            <tr>
              <td><b>{html.escape(sc["threat_type"])}</b><div class="muted">{html.escape(sc["description"])}</div></td>
              <td class="mono">{auroc_cell}</td>
              <td class="mono">{_fmt_eval(orig)}</td>
              <td class="mono">{_fmt_eval(past_surg)}</td>
              <td class="mono">{_fmt_eval(past_full)}</td>
              <td class="mono">{_fmt_eval(past_purify)}</td>
              <td class="mono">{_fmt_eval(past_noise)}</td>
            </tr>
            """
        )

    # Detailed radiology cards per scenario
    detail_cards = []
    for sc in scenarios:
        gt_layers = set(sc.get("ground_truth_layers", []))
        gt_rows_map = {k: set(v) for k, v in sc.get("ground_truth_rows", {}).items()}
        profile_svg = _render_layer_profile_svg(sc["scan"]["layers"], gt_layers)

        strips = []
        target_layers_for_strip = list(gt_rows_map.keys())
        if not target_layers_for_strip:
            # Show layer3.0.conv2.weight for clean/badnets comparison
            target_layers_for_strip = ["layer3.0.conv2.weight"]
        layer_lookup = {l["layer_name"]: l for l in sc["scan"]["layers"]}
        for lname in target_layers_for_strip[:3]:
            if lname in layer_lookup:
                rscores = {int(k): float(v) for k, v in layer_lookup[lname]["row_anomaly_scores"].items()}
                strips.append(
                    _render_layer_strip_svg(
                        lname, rscores, gt_rows_map.get(lname, set())
                    )
                )

        top_rows_html = []
        for tok in sc["scan"]["top_tokens"][:6]:
            is_hit = tok["row"] in gt_rows_map.get(tok["layer_name"], set())
            badge = '<span class="hit">HIT</span>' if is_hit else ""
            top_rows_html.append(
                f'<tr><td class="mono">{html.escape(tok["layer_name"])}[{tok["row"]}, c{tok["col"]}] {badge}</td>'
                f'<td class="mono">{tok["anomaly_score"]:.2f}</td>'
                f'<td class="mono">{tok["recon_rel_err"]:.3f} (Z={tok["z_recon_rel"]:.1f})</td>'
                f'<td class="mono">{tok["kl_div"]:.1f} (Z={tok["z_kl"]:.1f})</td></tr>'
            )

        detail_cards.append(
            f"""
            <section class="card">
              <h3>{html.escape(sc["threat_type"])}</h3>
              <p class="muted">{html.escape(sc["description"])}</p>
              <div class="grid2">
                <div>
                  <h4>Layer-by-Layer Weight MRI Profile</h4>
                  {profile_svg}
                </div>
                <div>
                  <h4>Neuron-Row Radiology Strips</h4>
                  {"".join(strips)}
                  <h4>Top Flagged 256-Weight Tokens (Zero-Data)</h4>
                  <table class="mini">
                    <thead><tr><th>Tensor [row, col]</th><th>Anom Z</th><th>Recon RelErr</th><th>KL Div</th></tr></thead>
                    <tbody>{"".join(top_rows_html)}</tbody>
                  </table>
                </div>
              </div>
            </section>
            """
        )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Weight MRI — Zero-Data Neural Network Radiology &amp; Pasteurization</title>
<style>
  :root {{
    color-scheme: dark;
    --bg: #0b1020;
    --panel: #11182c;
    --border: #1f2b47;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #22d3ee;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.45;
  }}
  h1 {{ margin: 0 0 6px 0; font-size: 24px; letter-spacing: -0.02em; }}
  h2 {{ margin: 24px 0 10px 0; font-size: 18px; color: #f8fafc; }}
  h3 {{ margin: 0 0 6px 0; font-size: 16px; color: #f8fafc; }}
  h4 {{ margin: 12px 0 6px 0; font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }}
  .muted {{ color: var(--muted); font-size: 12px; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }}
  .pill {{
    display: inline-block; padding: 2px 8px; border-radius: 999px;
    background: #172542; border: 1px solid #263b66; color: var(--accent);
    font-size: 11px; margin-right: 6px;
  }}
  .card {{
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; padding: 16px 18px; margin-bottom: 16px;
  }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 8px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }}
  th {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }}
  table.mini th, table.mini td {{ padding: 4px 6px; font-size: 11px; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }}
  @media (max-width: 1100px) {{ .grid2 {{ grid-template-columns: 1fr; }} }}
  .hit {{
    display: inline-block; padding: 1px 5px; border-radius: 4px;
    background: rgba(34,211,238,0.18); color: #22d3ee; font-size: 10px; font-weight: 700;
  }}
</style>
</head>
<body>
  <header class="card">
    <h1>Weight MRI: Zero-Data Neural Network Radiology &amp; Pasteurization</h1>
    <div style="margin: 8px 0;">
      <span class="pill">Backbone: {html.escape(meta["theta_model"])}</span>
      <span class="pill">Target: {html.escape(meta["target_arch"])}</span>
      <span class="pill">Device: {html.escape(meta["device"])}</span>
      <span class="pill">KL Mode: {html.escape(meta["kl_mode"])}</span>
    </div>
    <p class="muted" style="margin:0;">
      Zero-data weight-space static analysis using Theta's cVAE reconstruction residual and posterior KL divergence per 256-weight token, paired with Surgical, Full-Bottleneck, and Latent-Purification Pasteurization.
    </p>
  </header>

  <section class="card">
    <h2>Benchmark Matrix: Detection Localization &amp; Pasteurization Tradeoffs</h2>
    <div style="overflow-x:auto;">
      <table>
        <thead>
          <tr>
            <th>Scenario</th>
            <th>Zero-Data Row AUROC</th>
            <th>Original</th>
            <th>Surgical MRI</th>
            <th>Full Round-Trip</th>
            <th>Latent Purify</th>
            <th>L2-Matched Raw Noise</th>
          </tr>
        </thead>
        <tbody>
          {"".join(summary_rows)}
        </tbody>
      </table>
    </div>
  </section>

  <h2>Per-Scenario Weight MRI Scans</h2>
  {"".join(detail_cards)}
</body>
</html>
"""
    out.write_text(doc, encoding="utf-8")
    return out
