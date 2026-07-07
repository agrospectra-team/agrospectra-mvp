"""
AgroSpectra MVP · Web Interface (Streamlit)
===========================================
A simple, clear interface to run the synthetic data pipeline, the model and the
recommendation report from the browser.

Run:
    streamlit run app.py
"""

import sys
import os
import base64

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import altair as alt
import pandas as pd
import streamlit as st

from generate_data import generate
from train_model import train_from_df, FEATURES
from recommend import (
    build_recommendations, summarize, build_report_md, build_report_html,
    REPORT_COLS, _risk_level
)

# ----------------------------------------------------------------------------
# Page config + light styling
# ----------------------------------------------------------------------------
st.set_page_config(page_title="AgroSpectra MVP", page_icon="🌱", layout="wide")

st.markdown("""
<style>
  .block-container {padding-top: 2.2rem; max-width: 1150px;}
  h1, h2, h3 {color: #1b2a1f;}
  [data-testid="stMetricValue"] {color: #2e7d32;}
  .hero {
    background: linear-gradient(135deg, #2e7d32 0%, #1b5e20 100%);
    color: #fff; padding: 1.6rem 1.8rem; border-radius: 14px; margin-bottom: 1.4rem;
  }
  .hero h1 {color:#fff; margin:0 0 .3rem 0; font-size:1.9rem;}
  .hero p {margin:0; opacity:.92;}
  .risk-High {color:#c62828; font-weight:600;}
  .risk-Medium {color:#ef6c00; font-weight:600;}
  .risk-Low {color:#2e7d32; font-weight:600;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🌱 AgroSpectra · Irrigation-Need Prediction System</h1>
  <p>Simulates microplastic-driven water loss in Hüyük strawberry fields,
  predicts irrigation need with machine learning, and generates advice for the farmer.</p>
</div>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Sidebar · simulation controls
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Simulation Settings")
    n_fields = st.slider("Number of fields", 30, 400, 120, step=10)
    seasons = st.slider("Number of seasons", 1, 5, 3)
    seed = st.number_input("Random seed", value=42, step=1)
    st.caption("Because real-time soil analysis is expensive, fields are generated "
               "with a synthetic model based on measurements from the literature.")
    run = st.button("🚀 Run Pipeline", type="primary", width="stretch")

# ----------------------------------------------------------------------------
# Run the pipeline (keep results in session_state)
# ----------------------------------------------------------------------------
if run:
    with st.spinner("Generating data, training the model and preparing recommendations..."):
        data = generate(n_fields=n_fields, seasons=seasons, seed=int(seed))
        model, metrics = train_from_df(data, verbose=False)
        recs = build_recommendations(data, model, FEATURES)
        st.session_state.update({
            "data": data, "model": model, "metrics": metrics, "recs": recs,
        })

if "metrics" not in st.session_state:
    st.info("👈 Choose the settings on the left and press **Run Pipeline**.")
    st.stop()

metrics = st.session_state["metrics"]
recs = st.session_state["recs"]
model = st.session_state["model"]
data = st.session_state["data"]
mae = metrics["mae_m3_ha"]
summary = summarize(recs)

# ----------------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------------
tab_model, tab_recs, tab_report, tab_field = st.tabs(
    ["📊 Model & Error Margin", "💧 Recommendation Report",
     "📄 Farmer Report (HTML)", "🔬 Field Simulator"]
)

# --- Tab 1: Model performance ---------------------------------------------
with tab_model:
    st.subheader("Model Performance")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Error Margin (MAE)", f"{mae:,.0f} m³/ha",
              help="Mean Absolute Error — how far off is the prediction?")
    c2.metric("MAE / average", f"{metrics['mae_pct_of_mean']}%")
    c3.metric("R² (explained variance)", f"{metrics['all_models'][metrics['best_model']]['r2']:.3f}")
    c4.metric("Selected model", metrics["best_model"])

    st.divider()
    cl, cr = st.columns([1, 1])

    with cl:
        st.markdown("**Model Comparison**")
        comp = pd.DataFrame(metrics["all_models"]).T.reset_index()
        comp.columns = ["Model", "MAE (m³/ha)", "R²"]
        st.dataframe(comp, hide_index=True, width="stretch")
        st.caption(f"The model with the lowest MAE (**{metrics['best_model']}**) is selected automatically.")

    with cr:
        st.markdown("**Which Factor Drives Irrigation Need?**")
        fi = pd.DataFrame(metrics["feature_importance"])
        fi["color"] = fi["feature"].apply(
            lambda f: "Microplastic" if f == "microplastic_pe_kg" else "Other")
        chart = (
            alt.Chart(fi.head(8))
            .mark_bar()
            .encode(
                x=alt.X("importance:Q", title="Importance (permutation)"),
                y=alt.Y("feature:N", sort="-x", title=None),
                color=alt.Color("color:N",
                                scale=alt.Scale(domain=["Microplastic", "Other"],
                                                range=["#c62828", "#2e7d32"]),
                                legend=None),
            )
            .properties(height=260)
        )
        st.altair_chart(chart, width="stretch")
        st.caption("Microplastic density is one of the most influential factors — "
                   "which confirms the project's core thesis.")

# --- Tab 2: Recommendation report -----------------------------------------
with tab_recs:
    st.subheader("Water Savings Summary")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total savings potential",
              f"{summary['total_saving_m3']:,.0f} m³",
              f"{summary['avg_saving_pct']}%")
    c2.metric("Average per field", f"~{summary['avg_saving_ha']:,.0f} m³/ha")
    c3.metric("Fields analysed", f"{summary['n_fields']}")

    st.caption("Comparison: the farmer's current (usually excessive) irrigation vs. "
               "the model's true predicted need. Brief target: ~25% / 1,250 m³/ha.")
    st.divider()

    risk_filter = st.multiselect("Filter by risk level",
                                 ["High", "Medium", "Low"],
                                 default=["High", "Medium", "Low"])
    view = recs[recs["risk"].isin(risk_filter)].sort_values(
        "saving_m3_ha", ascending=False)[REPORT_COLS]

    st.dataframe(
        view, hide_index=True, width="stretch",
        column_config={
            "field_id": "Field",
            "risk": "Risk",
            "microplastic_pe_kg": st.column_config.NumberColumn("Microplastic (p/kg)", format="%d"),
            "organic_matter_pct": st.column_config.NumberColumn("Organic %", format="%.1f"),
            "current_use_m3_ha": st.column_config.NumberColumn("Current (m³/ha)", format="%d"),
            "predicted_need_m3_ha": st.column_config.NumberColumn("Recommended (m³/ha)", format="%d"),
            "saving_m3_ha": st.column_config.NumberColumn("Savings (m³/ha)", format="%d"),
            "saving_pct": st.column_config.NumberColumn("%", format="%.0f"),
            "recommendation": "Recommendation",
        },
    )

    st.divider()
    d1, d2, d3 = st.columns(3)
    d1.download_button("⬇️ Recommendations (CSV)",
                       recs[REPORT_COLS].to_csv(index=False).encode("utf-8"),
                       "recommendations.csv", "text/csv", width="stretch")
    d2.download_button("⬇️ Report (Markdown)",
                       build_report_md(recs, metrics).encode("utf-8"),
                       "report.md", "text/markdown", width="stretch")
    d3.download_button("⬇️ Raw data (CSV)",
                       data.to_csv(index=False).encode("utf-8"),
                       "fields.csv", "text/csv", width="stretch")

# --- Tab 3: Rendered HTML farmer report -----------------------------------
with tab_report:
    st.subheader("Farmer-Friendly Report")
    st.caption("Plain-language report with a chart, made to share with the farmer. "
               "Technical details are in the appendix at the bottom.")
    report_html = build_report_html(recs, metrics)
    data_uri = "data:text/html;base64," + base64.b64encode(
        report_html.encode("utf-8")).decode("ascii")
    st.iframe(data_uri, height=900)
    st.download_button("⬇️ Download report (HTML)",
                       report_html.encode("utf-8"),
                       "report.html", "text/html", width="stretch")

# --- Tab 4: Single-field simulator ----------------------------------------
with tab_field:
    st.subheader("Single-Field 'What-If' Simulator")
    st.caption("Change a field's properties and see how the irrigation need shifts. "
               "Raise microplastic to observe its effect.")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**🧪 Soil**")
        microplastic = st.slider("Microplastic (particles/kg)", 5, 500, 200)
        clay = st.slider("Clay content (%)", 28, 55, 40)
        organic = st.slider("Organic matter (%)", 0.6, 3.5, 1.5, 0.1)
        soil_moisture = st.slider("Soil moisture (satellite, %)", 8, 35, 20)
        mulch_years = st.slider("Years of mulch use", 0, 20, 6)
    with col2:
        st.markdown("**🌤️ Weather**")
        temp = st.slider("Temperature (°C)", 18, 32, 25)
        humidity = st.slider("Humidity (%)", 30, 75, 50)
        wind = st.slider("Wind (m/s)", 0.5, 5.0, 2.0, 0.1)
        solar = st.slider("Solar radiation (MJ/m²)", 12, 28, 20)
    with col3:
        st.markdown("**📅 Season & Water**")
        rain = st.slider("Seasonal rainfall (mm)", 50, 300, 150)
        season_days = st.slider("Season length (days)", 120, 180, 150)

    row = pd.DataFrame([{
        "mulch_years": mulch_years, "microplastic_pe_kg": microplastic,
        "clay_pct": clay, "organic_matter_pct": organic,
        "soil_moisture_pct": soil_moisture, "temp_c": temp,
        "humidity_pct": humidity, "wind_ms": wind, "solar_mj": solar,
        "rain_mm": rain, "season_days": season_days,
    }])[FEATURES]

    pred = float(model.predict(row)[0])
    risk = _risk_level(microplastic)

    st.divider()
    r1, r2 = st.columns([1, 2])
    r1.metric("Predicted irrigation need", f"{pred:,.0f} m³/ha", f"± {mae:,.0f} (MAE)")
    r2.markdown(f"### Risk: <span class='risk-{risk}'>{risk}</span>",
                unsafe_allow_html=True)
    if risk == "High":
        r2.write("High microplastic: switch to biodegradable mulch, add organic matter, "
                 "and reduce irrigation gradually while monitoring.")
    elif risk == "Medium":
        r2.write("Medium microplastic: collect the mulch film at season end and recycle it.")
    else:
        r2.write("Low risk: the current irrigation plan is likely balanced.")

st.markdown("---")
st.caption("AgroSpectra · Module 1 Technical MVP · synthetic data + scikit-learn")
