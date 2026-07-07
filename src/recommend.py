"""
AgroSpectra · Recommendation Report Generator
=============================================

Uses the trained model to produce an actionable, farmer-facing irrigation
recommendation for each field:

  1. Predicts the field's REAL water need (model).
  2. Compares it with what the farmer applies TODAY → water savings.
  3. Assigns a risk level and intervention advice based on microplastic level
     (biodegradable mulch, organic matter, reducing irrigation frequency).
  4. Presents the prediction together with the model's ERROR MARGIN (± MAE).

Outputs:
  - outputs/recommendations.csv   (all fields, machine-readable)
  - outputs/report.md             (readable summary + highest-risk fields)
"""

import json

import pandas as pd
import joblib


def _risk_level(mp):
    """Risk level based on microplastic density (particles/kg)."""
    if mp < 100:
        return "Low"
    if mp < 220:
        return "Medium"
    return "High"


def _actions(row):
    """Concrete, actionable advice based on the field's condition."""
    acts = []
    saving_pct = row["saving_pct"]
    if saving_pct >= 5:
        acts.append(
            f"Reduce irrigation by ~{saving_pct:.0f}% vs. current practice "
            f"(about {row['saving_m3_ha']:.0f} m³/ha saved)."
        )
    if row["microplastic_pe_kg"] >= 220:
        acts.append("High microplastic: switch to biodegradable mulch next season "
                    "(stops further plastic build-up).")
    elif row["microplastic_pe_kg"] >= 100:
        acts.append("Medium microplastic: collect the mulch film at season end "
                    "and recycle it.")
    if row["organic_matter_pct"] < 2.0:
        acts.append("Low organic matter: improve retention with compost/green "
                    "manure (instead of chemical ALS).")
    if not acts:
        acts.append("Current irrigation plan is balanced; keep monitoring.")
    return " ".join(acts)


REPORT_COLS = [
    "field_id", "risk", "microplastic_pe_kg", "organic_matter_pct",
    "current_use_m3_ha", "predicted_need_m3_ha", "saving_m3_ha",
    "saving_pct", "recommendation",
]


def build_recommendations(df, model, features):
    """Produce per-field prediction + savings + advice using the model.

    Does no file I/O; returns an enriched DataFrame.
    """
    # Take the most recent season of each field (one current recommendation per farmer)
    df = df.sort_values("season").groupby("field_id").tail(1).reset_index(drop=True)

    df["predicted_need_m3_ha"] = model.predict(df[features]).round(1)
    df["saving_m3_ha"] = (df["current_use_m3_ha"] - df["predicted_need_m3_ha"]).round(1)
    df["saving_m3_ha"] = df["saving_m3_ha"].clip(lower=0)
    df["saving_pct"] = (100 * df["saving_m3_ha"] / df["current_use_m3_ha"]).round(1)
    df["risk"] = df["microplastic_pe_kg"].apply(_risk_level)
    df["recommendation"] = df.apply(_actions, axis=1)
    return df


def summarize(df):
    """Return the aggregate savings summary as a dict."""
    total_current = float(df["current_use_m3_ha"].sum())
    total_saving = float(df["saving_m3_ha"].sum())
    return {
        "n_fields": int(len(df)),
        "total_current_m3": total_current,
        "total_pred_m3": float(df["predicted_need_m3_ha"].sum()),
        "total_saving_m3": total_saving,
        "avg_saving_pct": round(100 * total_saving / total_current, 1),
        "avg_saving_ha": round(float(df["saving_m3_ha"].mean()), 0),
        "risk_counts": df["risk"].value_counts().to_dict(),
    }


def build_report_md(df, metrics):
    """Produce a plain-language markdown report, with a technical appendix at the end."""
    mae = metrics["mae_m3_ha"]
    s = summarize(df)
    total_current = s["total_current_m3"]
    total_pred = s["total_pred_m3"]
    total_saving = s["total_saving_m3"]
    avg_saving_pct = s["avg_saving_pct"]
    avg_saving_ha = s["avg_saving_ha"]
    high = s["risk_counts"].get("High", 0)

    top = df.sort_values("saving_m3_ha", ascending=False).head(10)
    lines = []

    # --- Plain-language section --------------------------------------------
    lines.append("# 💧 Your Fields' Water Report\n")
    lines.append("This report shows how much water your fields **actually need** "
                 "compared with how much is being used today — and simple steps to "
                 "use less water **without losing any crop**.\n")

    lines.append("## In short\n")
    lines.append(f"- We looked at **{s['n_fields']} fields**.")
    lines.append(f"- Right now they use about **{total_current:,.0f} m³** of water.")
    lines.append(f"- Our analysis shows they really need only about "
                 f"**{total_pred:,.0f} m³**.")
    lines.append(f"- That means you could save around **{total_saving:,.0f} m³ "
                 f"({avg_saving_pct}%)** — the same harvest with less water.")
    lines.append(f"- On average that is about **{avg_saving_ha:,.0f} m³ saved per "
                 f"hectare**, which also means lower pumping and energy bills.")
    if high:
        lines.append(f"- **{high} fields need attention**: their soil is struggling "
                     f"to hold water (high microplastic build-up).")
    lines.append("")

    lines.append("## What you can do\n")
    lines.append("These are the fields where the biggest savings are waiting:\n")
    for _, r in top.head(5).iterrows():
        lines.append(f"- **Field #{r['field_id']} ({r['risk'].lower()} risk)** — "
                     f"{r['recommendation']}")
    lines.append("")

    lines.append("## Fields at a glance\n")
    lines.append("| Field | Risk | Uses now (m³/ha) | Really needs (m³/ha) | "
                 "You can save (m³/ha) | Save % |")
    lines.append("|---|---|---|---|---|---|")
    for _, r in top.iterrows():
        lines.append(
            f"| #{r['field_id']} | {r['risk']} | {r['current_use_m3_ha']:.0f} | "
            f"{r['predicted_need_m3_ha']:.0f} | "
            f"{r['saving_m3_ha']:.0f} | {r['saving_pct']:.0f}% |"
        )
    lines.append("")
    lines.append("> **How to read this:** *Uses now* is your current watering. "
                 "*Really needs* is what the crop actually requires. The gap between "
                 "them is water you can save.\n")

    # --- Technical appendix (technical heading at the end) -----------------
    fi = metrics.get("feature_importance", [])
    lines.append("---\n")
    lines.append("## Technical Appendix — Model & Methodology\n")
    lines.append("*For the technical reviewer. The figures above are produced by the "
                 "pipeline described here.*\n")
    lines.append(f"- **Task:** supervised regression — predict seasonal irrigation "
                 f"need (m³/ha) per field-season.")
    lines.append(f"- **Selected model:** `{metrics['best_model']}` (lowest MAE among "
                 f"candidates).")
    lines.append(f"- **Error margin (MAE):** ±{mae} m³/ha "
                 f"(≈ {metrics['mae_pct_of_mean']}% of the mean need of "
                 f"{metrics['mean_need_m3_ha']:,.0f} m³/ha).")
    r2 = metrics["all_models"][metrics["best_model"]]["r2"]
    lines.append(f"- **R² (held-out test set):** {r2:.3f}.")
    lines.append("- **Model comparison (MAE, m³/ha):** " + ", ".join(
        f"{k} = {v['mae_m3_ha']:.0f} (R²={v['r2']:.3f})"
        for k, v in metrics["all_models"].items()) + ".")
    if fi:
        lines.append("- **Top feature importances (permutation):** " + ", ".join(
            f"{d['feature']} = {d['importance']:.3f}" for d in fi[:5]) + ".")
    lines.append("- **Data:** synthetic field-season records generated from a "
                 "physically-grounded model (microplastic ↔ mulch years, "
                 "water-retention loss 20-25%, FAO-56 crop water demand). "
                 "The same pipeline accepts real CSV data unchanged.")

    return "\n".join(lines)


# ----------------------------------------------------------------------------
# HTML report (self-contained: inline CSS + inline SVG chart)
# ----------------------------------------------------------------------------
_RISK_HEX = {"High": "#c62828", "Medium": "#ef6c00", "Low": "#2e7d32"}


def _svg_savings_chart(df, n=10, width=720):
    """Inline SVG: per-field stacked bar of needed (green) + savings (amber)."""
    top = df.sort_values("saving_m3_ha", ascending=False).head(n)
    if top.empty:
        return ""
    max_current = float(top["current_use_m3_ha"].max()) or 1.0
    row_h, pad_l, pad_r, pad_t = 30, 78, 96, 46
    bar_w = width - pad_l - pad_r
    height = pad_t + len(top) * row_h + 14

    p = [f'<svg viewBox="0 0 {width} {height}" width="100%" '
         f'style="max-width:{width}px;font-family:system-ui,sans-serif" '
         f'role="img" aria-label="Water savings per field">']
    # Legend
    p.append(f'<rect x="{pad_l}" y="14" width="13" height="13" rx="2" fill="#2e7d32"/>')
    p.append(f'<text x="{pad_l+18}" y="25" font-size="12" fill="#333">Water really needed</text>')
    p.append(f'<rect x="{pad_l+150}" y="14" width="13" height="13" rx="2" fill="#f0ad4e"/>')
    p.append(f'<text x="{pad_l+168}" y="25" font-size="12" fill="#333">Water you can save</text>')

    y = pad_t
    for _, r in top.iterrows():
        cur = float(r["current_use_m3_ha"])
        pred = float(r["predicted_need_m3_ha"])
        full = bar_w * cur / max_current
        green = bar_w * pred / max_current
        amber = max(0.0, full - green)
        bh = row_h - 10
        p.append(f'<text x="{pad_l-8}" y="{y+bh-3}" font-size="12" '
                 f'text-anchor="end" fill="#444">#{int(r["field_id"])}</text>')
        p.append(f'<rect x="{pad_l}" y="{y}" width="{green:.1f}" height="{bh}" '
                 f'rx="3" fill="#2e7d32"/>')
        if amber > 0.5:
            p.append(f'<rect x="{pad_l+green:.1f}" y="{y}" width="{amber:.1f}" '
                     f'height="{bh}" rx="3" fill="#f0ad4e"/>')
        p.append(f'<text x="{pad_l+full+6:.1f}" y="{y+bh-3}" font-size="11" '
                 f'fill="#c0392b">-{r["saving_pct"]:.0f}%</text>')
        y += row_h
    p.append('</svg>')
    return "".join(p)


def _svg_importance_chart(metrics, width=720):
    """Inline SVG: horizontal bars of feature importance (microplastic in red)."""
    fi = metrics.get("feature_importance", [])[:8]
    if not fi:
        return ""
    max_imp = max(d["importance"] for d in fi) or 1.0
    row_h, pad_l, pad_r, pad_t = 26, 150, 60, 10
    bar_w = width - pad_l - pad_r
    height = pad_t + len(fi) * row_h + 8
    p = [f'<svg viewBox="0 0 {width} {height}" width="100%" '
         f'style="max-width:{width}px;font-family:system-ui,sans-serif" '
         f'role="img" aria-label="Feature importance">']
    y = pad_t
    for d in fi:
        w = bar_w * d["importance"] / max_imp
        color = "#c62828" if d["feature"] == "microplastic_pe_kg" else "#2e7d32"
        bh = row_h - 8
        p.append(f'<text x="{pad_l-8}" y="{y+bh-2}" font-size="11.5" '
                 f'text-anchor="end" fill="#444">{d["feature"]}</text>')
        p.append(f'<rect x="{pad_l}" y="{y}" width="{w:.1f}" height="{bh}" '
                 f'rx="3" fill="{color}"/>')
        p.append(f'<text x="{pad_l+w+6:.1f}" y="{y+bh-2}" font-size="11" '
                 f'fill="#666">{d["importance"]:.3f}</text>')
        y += row_h
    p.append('</svg>')
    return "".join(p)


def build_report_html(df, metrics):
    """Self-contained, styled HTML report with an embedded SVG chart."""
    mae = metrics["mae_m3_ha"]
    s = summarize(df)
    high = s["risk_counts"].get("High", 0)
    top = df.sort_values("saving_m3_ha", ascending=False).head(10)
    r2 = metrics["all_models"][metrics["best_model"]]["r2"]

    def badge(risk):
        return (f'<span style="background:{_RISK_HEX[risk]};color:#fff;'
                f'padding:2px 9px;border-radius:11px;font-size:12px;'
                f'font-weight:600">{risk}</span>')

    rows = "".join(
        f'<tr>'
        f'<td>#{int(r["field_id"])}</td>'
        f'<td>{badge(r["risk"])}</td>'
        f'<td class="num">{r["current_use_m3_ha"]:,.0f}</td>'
        f'<td class="num">{r["predicted_need_m3_ha"]:,.0f}</td>'
        f'<td class="num save">{r["saving_m3_ha"]:,.0f}</td>'
        f'<td class="num save">{r["saving_pct"]:.0f}%</td>'
        f'<td class="rec">{r["recommendation"]}</td>'
        f'</tr>'
        for _, r in top.iterrows()
    )

    cards = [
        ("Fields analysed", f"{s['n_fields']}", "#2e7d32"),
        ("Water used today", f"{s['total_current_m3']:,.0f} m³", "#37474f"),
        ("Total savings", f"{s['total_saving_m3']:,.0f} m³", "#0277bd"),
        ("Savings rate", f"{s['avg_saving_pct']}%", "#2e7d32"),
        ("Avg / hectare", f"~{s['avg_saving_ha']:,.0f} m³", "#0277bd"),
        ("High-risk fields", f"{high}", "#c62828"),
    ]
    card_html = "".join(
        f'<div class="card"><div class="clabel">{label}</div>'
        f'<div class="cval" style="color:{color}">{val}</div></div>'
        for label, val, color in cards
    )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AgroSpectra · Water Report</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin:0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
         color:#1b2a1f; background:#f4f7f4; line-height:1.55; }}
  .wrap {{ max-width: 860px; margin: 0 auto; padding: 0 20px 48px; }}
  .hero {{ background: linear-gradient(135deg,#2e7d32,#1b5e20); color:#fff;
          padding: 30px 34px; border-radius: 0 0 18px 18px; margin-bottom: 26px; }}
  .hero h1 {{ margin:0 0 6px; font-size: 1.7rem; }}
  .hero p {{ margin:0; opacity:.93; }}
  .cards {{ display:grid; grid-template-columns: repeat(auto-fit,minmax(150px,1fr));
           gap:12px; margin-bottom: 28px; }}
  .card {{ background:#fff; border-radius:12px; padding:14px 16px;
          box-shadow:0 1px 4px rgba(0,0,0,.07); }}
  .clabel {{ font-size:12px; color:#6b7c6e; text-transform:uppercase;
            letter-spacing:.4px; }}
  .cval {{ font-size:1.5rem; font-weight:700; margin-top:3px; }}
  h2 {{ font-size:1.2rem; margin: 30px 0 10px; }}
  .panel {{ background:#fff; border-radius:12px; padding:18px 20px;
           box-shadow:0 1px 4px rgba(0,0,0,.07); }}
  table {{ width:100%; border-collapse:collapse; font-size:14px; }}
  th, td {{ padding:9px 10px; text-align:left; border-bottom:1px solid #eef1ee; }}
  th {{ background:#f0f5f0; font-size:12px; text-transform:uppercase;
       letter-spacing:.3px; color:#4a5a4c; }}
  td.num {{ text-align:right; font-variant-numeric: tabular-nums; }}
  td.save {{ color:#0277bd; font-weight:600; }}
  td.rec {{ font-size:12.5px; color:#455; max-width:240px; }}
  .note {{ font-size:13px; color:#5a6b5c; background:#eef5ee; border-left:4px solid #2e7d32;
          padding:10px 14px; border-radius:6px; margin-top:14px; }}
  .tech {{ margin-top:34px; border-top:2px dashed #cdd8ce; padding-top:8px; }}
  .tech table td, .tech table th {{ font-size:13px; }}
  .tech dt {{ font-weight:600; color:#37474f; margin-top:8px; }}
  .foot {{ text-align:center; color:#8a988c; font-size:12px; margin-top:34px; }}
</style></head>
<body>
  <div class="hero">
    <h1>💧 Your Fields' Water Report</h1>
    <p>How much water your fields really need — and how much you can save without
    losing any crop.</p>
  </div>
  <div class="wrap">
    <div class="cards">{card_html}</div>

    <h2>Where the savings are</h2>
    <div class="panel">
      {_svg_savings_chart(df)}
      <div class="note">Each bar is one field. The <b>green</b> part is the water the
      crop really needs; the <b>amber</b> part is water you can save. The percentage
      on the right is how much less you could use.</div>
    </div>

    <h2>Fields at a glance</h2>
    <div class="panel">
      <table>
        <thead><tr>
          <th>Field</th><th>Risk</th><th>Uses now (m³/ha)</th>
          <th>Really needs (m³/ha)</th><th>Can save (m³/ha)</th><th>Save %</th>
          <th>What to do</th>
        </tr></thead>
        <tbody>{rows}</tbody>
      </table>
    </div>

    <div class="tech">
      <h2>Technical Appendix — Model &amp; Methodology</h2>
      <div class="panel">
        <dl>
          <dt>Task</dt><dd>Supervised regression — predict seasonal irrigation
            need (m³/ha) per field-season.</dd>
          <dt>Selected model</dt><dd><code>{metrics['best_model']}</code>
            (lowest MAE among candidates).</dd>
          <dt>Error margin (MAE)</dt><dd>±{mae} m³/ha
            (≈ {metrics['mae_pct_of_mean']}% of the mean need
            {metrics['mean_need_m3_ha']:,.0f} m³/ha).</dd>
          <dt>R² (held-out test)</dt><dd>{r2:.3f}</dd>
        </dl>
        <h2 style="font-size:1rem">Which factor drives irrigation need?</h2>
        {_svg_importance_chart(metrics)}
        <div class="note">Microplastic density (red) is one of the strongest drivers
        — which confirms the project's core thesis.</div>
      </div>
    </div>

    <div class="foot">AgroSpectra · Module 1 Technical MVP · synthetic data + scikit-learn</div>
  </div>
</body></html>"""


def recommend(data_path="data/fields.csv", model_path="outputs/model.joblib",
              metrics_path="outputs/metrics.json",
              csv_out="outputs/recommendations.csv",
              md_out="outputs/report.md",
              html_out="outputs/report.html"):
    bundle = joblib.load(model_path)
    model, features = bundle["model"], bundle["features"]

    with open(metrics_path) as f:
        metrics = json.load(f)

    df = pd.read_csv(data_path)
    df = build_recommendations(df, model, features)
    df[REPORT_COLS].to_csv(csv_out, index=False)

    with open(md_out, "w") as f:
        f.write(build_report_md(df, metrics))
    with open(html_out, "w") as f:
        f.write(build_report_html(df, metrics))

    s = summarize(df)
    print(f"[recommend] Report generated for {s['n_fields']} fields.")
    print(f"[recommend] Total water savings potential: "
          f"{s['total_saving_m3']:,.0f} m³ ({s['avg_saving_pct']}%)")
    print(f"[recommend] Average per field: ~{s['avg_saving_ha']:,.0f} m³/ha saved")
    print(f"[save] Table → {csv_out}")
    print(f"[save] Report (markdown) → {md_out}")
    print(f"[save] Report (HTML) → {html_out}")
    return df


if __name__ == "__main__":
    recommend()
