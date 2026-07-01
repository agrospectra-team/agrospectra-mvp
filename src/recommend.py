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
    """Produce the readable markdown report as text."""
    mae = metrics["mae_m3_ha"]
    s = summarize(df)
    total_current = s["total_current_m3"]
    total_pred = s["total_pred_m3"]
    total_saving = s["total_saving_m3"]
    avg_saving_pct = s["avg_saving_pct"]
    avg_saving_ha = s["avg_saving_ha"]

    top = df.sort_values("saving_m3_ha", ascending=False).head(10)
    lines = []
    lines.append("# AgroSpectra · Irrigation Recommendation Report\n")
    lines.append(f"_Model: {metrics['best_model']} · "
                 f"Error margin (MAE): ±{mae} m³/ha_\n")
    lines.append("## Overview\n")
    lines.append(f"- Fields analysed: **{s['n_fields']}**")
    lines.append(f"- Farmers' current total water use: "
                 f"**{total_current:,.0f} m³**")
    lines.append(f"- AI-recommended total need: **{total_pred:,.0f} m³**")
    lines.append(f"- Total savings potential: **{total_saving:,.0f} m³ "
                 f"({avg_saving_pct}%)**")
    lines.append(f"- Average savings per field: **~{avg_saving_ha:,.0f} m³/ha**")
    lines.append(f"- Risk distribution: " + ", ".join(
        f"{k}: {v}" for k, v in df["risk"].value_counts().items()) + "\n")

    lines.append("## Top 10 Fields by Savings Potential\n")
    lines.append("| Field | Risk | Microplastic (p/kg) | Current (m³/ha) | "
                 "Recommended ±MAE (m³/ha) | Savings (m³/ha) | % |")
    lines.append("|---|---|---|---|---|---|---|")
    for _, r in top.iterrows():
        lines.append(
            f"| #{r['field_id']} | {r['risk']} | {r['microplastic_pe_kg']:.0f} | "
            f"{r['current_use_m3_ha']:.0f} | "
            f"{r['predicted_need_m3_ha']:.0f} ± {mae:.0f} | "
            f"{r['saving_m3_ha']:.0f} | {r['saving_pct']:.0f}% |"
        )

    lines.append("\n## Sample Field Recommendations\n")
    for _, r in top.head(3).iterrows():
        lines.append(f"**Field #{r['field_id']} ({r['risk']} risk)** — "
                     f"{r['recommendation']}\n")

    return "\n".join(lines)


def recommend(data_path="data/fields.csv", model_path="outputs/model.joblib",
              metrics_path="outputs/metrics.json",
              csv_out="outputs/recommendations.csv",
              md_out="outputs/report.md"):
    bundle = joblib.load(model_path)
    model, features = bundle["model"], bundle["features"]

    with open(metrics_path) as f:
        metrics = json.load(f)

    df = pd.read_csv(data_path)
    df = build_recommendations(df, model, features)
    df[REPORT_COLS].to_csv(csv_out, index=False)

    with open(md_out, "w") as f:
        f.write(build_report_md(df, metrics))

    s = summarize(df)
    print(f"[recommend] Report generated for {s['n_fields']} fields.")
    print(f"[recommend] Total water savings potential: "
          f"{s['total_saving_m3']:,.0f} m³ ({s['avg_saving_pct']}%)")
    print(f"[recommend] Average per field: ~{s['avg_saving_ha']:,.0f} m³/ha saved")
    print(f"[save] Table → {csv_out}")
    print(f"[save] Report → {md_out}")
    return df


if __name__ == "__main__":
    recommend()
