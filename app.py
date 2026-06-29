"""
AgroSpectra MVP · Web Arayüzü (Streamlit)
=========================================
Sentetik veri hattını, modeli ve tavsiye raporunu tarayıcıdan çalıştırmak için
basit, anlaşılır bir arayüz.

Çalıştırma:
    streamlit run app.py
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import altair as alt
import pandas as pd
import streamlit as st

from generate_data import generate
from train_model import train_from_df, FEATURES
from recommend import (
    build_recommendations, summarize, build_report_md, REPORT_COLS, _risk_level
)

# ----------------------------------------------------------------------------
# Sayfa ayarı + hafif stil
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
  .risk-Yüksek {color:#c62828; font-weight:600;}
  .risk-Orta {color:#ef6c00; font-weight:600;}
  .risk-Düşük {color:#2e7d32; font-weight:600;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🌱 AgroSpectra · Sulama İhtiyacı Tahmin Sistemi</h1>
  <p>Hüyük çilek tarlalarında mikroplastik kaynaklı su kaybını simüle eder,
  makine öğrenmesiyle sulama ihtiyacını tahmin eder ve çiftçiye tavsiye üretir.</p>
</div>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Kenar çubuğu · simülasyon kontrolleri
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Simülasyon Ayarları")
    n_fields = st.slider("Tarla sayısı", 30, 400, 120, step=10)
    seasons = st.slider("Sezon sayısı", 1, 5, 3)
    seed = st.number_input("Rastgelelik tohumu (seed)", value=42, step=1)
    st.caption("Gerçek zamanlı toprak analizi pahalı olduğu için tarlalar "
               "literatürdeki ölçümlere dayalı sentetik bir modelle üretilir.")
    run = st.button("🚀 Hattı Çalıştır", type="primary", width="stretch")

# ----------------------------------------------------------------------------
# Hattı çalıştır (sonuçları session_state'te sakla)
# ----------------------------------------------------------------------------
if run:
    with st.spinner("Veri üretiliyor, model eğitiliyor ve tavsiyeler hazırlanıyor..."):
        data = generate(n_fields=n_fields, seasons=seasons, seed=int(seed))
        model, metrics = train_from_df(data, verbose=False)
        recs = build_recommendations(data, model, FEATURES)
        st.session_state.update({
            "data": data, "model": model, "metrics": metrics, "recs": recs,
        })

if "metrics" not in st.session_state:
    st.info("👈 Soldaki ayarları seçip **Hattı Çalıştır** butonuna basın.")
    st.stop()

metrics = st.session_state["metrics"]
recs = st.session_state["recs"]
model = st.session_state["model"]
data = st.session_state["data"]
mae = metrics["mae_m3_ha"]
summary = summarize(recs)

# ----------------------------------------------------------------------------
# Sekmeler
# ----------------------------------------------------------------------------
tab_model, tab_recs, tab_field = st.tabs(
    ["📊 Model & Hata Payı", "💧 Tavsiye Raporu", "🔬 Tarla Simülatörü"]
)

# --- Sekme 1: Model performansı -------------------------------------------
with tab_model:
    st.subheader("Model Performansı")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Hata Payı (MAE)", f"{mae:,.0f} m³/ha",
              help="Ortalama Mutlak Hata — tahmin ne kadar şaşıyor?")
    c2.metric("MAE / ortalama", f"%{metrics['mae_pct_of_mean']}")
    c3.metric("R² (açıklanan varyans)", f"{metrics['all_models'][metrics['best_model']]['r2']:.3f}")
    c4.metric("Seçilen model", metrics["best_model"])

    st.divider()
    cl, cr = st.columns([1, 1])

    with cl:
        st.markdown("**Model Karşılaştırması**")
        comp = pd.DataFrame(metrics["all_models"]).T.reset_index()
        comp.columns = ["Model", "MAE (m³/ha)", "R²"]
        st.dataframe(comp, hide_index=True, width="stretch")
        st.caption(f"MAE'si en düşük model (**{metrics['best_model']}**) otomatik seçilir.")

    with cr:
        st.markdown("**Hangi Faktör Sulama İhtiyacını Belirliyor?**")
        fi = pd.DataFrame(metrics["feature_importance"])
        fi["renk"] = fi["feature"].apply(
            lambda f: "Mikroplastik" if f == "microplastic_pe_kg" else "Diğer")
        chart = (
            alt.Chart(fi.head(8))
            .mark_bar()
            .encode(
                x=alt.X("importance:Q", title="Önem (permütasyon)"),
                y=alt.Y("feature:N", sort="-x", title=None),
                color=alt.Color("renk:N",
                                scale=alt.Scale(domain=["Mikroplastik", "Diğer"],
                                                range=["#c62828", "#2e7d32"]),
                                legend=None),
            )
            .properties(height=260)
        )
        st.altair_chart(chart, width="stretch")
        st.caption("Mikroplastik yoğunluğu en etkili faktörlerden biri — "
                   "projenin temel tezini doğrular.")

# --- Sekme 2: Tavsiye raporu ----------------------------------------------
with tab_recs:
    st.subheader("Su Tasarrufu Özeti")
    c1, c2, c3 = st.columns(3)
    c1.metric("Toplam tasarruf potansiyeli",
              f"{summary['total_saving_m3']:,.0f} m³",
              f"%{summary['avg_saving_pct']}")
    c2.metric("Tarla başına ortalama", f"~{summary['avg_saving_ha']:,.0f} m³/ha")
    c3.metric("Analiz edilen tarla", f"{summary['n_fields']}")

    st.caption("Karşılaştırma: çiftçinin bugünkü (genelde fazla) sulaması vs. "
               "modelin önerdiği gerçek ihtiyaç. Brief hedefi: ~%25 / 1.250 m³/ha.")
    st.divider()

    risk_filter = st.multiselect("Risk seviyesine göre filtrele",
                                 ["Yüksek", "Orta", "Düşük"],
                                 default=["Yüksek", "Orta", "Düşük"])
    view = recs[recs["risk"].isin(risk_filter)].sort_values(
        "saving_m3_ha", ascending=False)[REPORT_COLS]

    st.dataframe(
        view, hide_index=True, width="stretch",
        column_config={
            "field_id": "Tarla",
            "risk": "Risk",
            "microplastic_pe_kg": st.column_config.NumberColumn("Mikroplastik (pk/kg)", format="%d"),
            "organic_matter_pct": st.column_config.NumberColumn("Organik %", format="%.1f"),
            "current_use_m3_ha": st.column_config.NumberColumn("Mevcut (m³/ha)", format="%d"),
            "predicted_need_m3_ha": st.column_config.NumberColumn("Önerilen (m³/ha)", format="%d"),
            "saving_m3_ha": st.column_config.NumberColumn("Tasarruf (m³/ha)", format="%d"),
            "saving_pct": st.column_config.NumberColumn("%", format="%.0f"),
            "recommendation": "Tavsiye",
        },
    )

    st.divider()
    d1, d2, d3 = st.columns(3)
    d1.download_button("⬇️ Tavsiyeler (CSV)",
                       recs[REPORT_COLS].to_csv(index=False).encode("utf-8"),
                       "recommendations.csv", "text/csv", width="stretch")
    d2.download_button("⬇️ Rapor (Markdown)",
                       build_report_md(recs, metrics).encode("utf-8"),
                       "report.md", "text/markdown", width="stretch")
    d3.download_button("⬇️ Ham veri (CSV)",
                       data.to_csv(index=False).encode("utf-8"),
                       "fields.csv", "text/csv", width="stretch")

# --- Sekme 3: Tek tarla simülatörü ----------------------------------------
with tab_field:
    st.subheader("Tek Tarla 'Ya Olsaydı?' Simülatörü")
    st.caption("Bir tarlanın özelliklerini değiştirip sulama ihtiyacının nasıl "
               "değiştiğini görün. Mikroplastiği artırıp etkisini gözlemleyin.")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**🧪 Toprak**")
        microplastic = st.slider("Mikroplastik (partikül/kg)", 5, 500, 200)
        clay = st.slider("Kil oranı (%)", 28, 55, 40)
        organic = st.slider("Organik madde (%)", 0.6, 3.5, 1.5, 0.1)
        soil_moisture = st.slider("Toprak nemi (uydu, %)", 8, 35, 20)
        mulch_years = st.slider("Malç kullanım yılı", 0, 20, 6)
    with col2:
        st.markdown("**🌤️ Hava**")
        temp = st.slider("Sıcaklık (°C)", 18, 32, 25)
        humidity = st.slider("Nem (%)", 30, 75, 50)
        wind = st.slider("Rüzgâr (m/s)", 0.5, 5.0, 2.0, 0.1)
        solar = st.slider("Güneşlenme (MJ/m²)", 12, 28, 20)
    with col3:
        st.markdown("**📅 Sezon & Su**")
        rain = st.slider("Sezon yağışı (mm)", 50, 300, 150)
        season_days = st.slider("Sezon uzunluğu (gün)", 120, 180, 150)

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
    r1.metric("Tahmini sulama ihtiyacı", f"{pred:,.0f} m³/ha", f"± {mae:,.0f} (MAE)")
    r2.markdown(f"### Risk: <span class='risk-{risk}'>{risk}</span>",
                unsafe_allow_html=True)
    if risk == "Yüksek":
        r2.write("Yüksek mikroplastik: biyobozunur malça geçin, organik madde ekleyin; "
                 "sulamayı kademeli azaltarak gözlemleyin.")
    elif risk == "Orta":
        r2.write("Orta mikroplastik: malç filmini sezon sonunda toplayıp geri dönüşüme verin.")
    else:
        r2.write("Düşük risk: mevcut sulama planı büyük olasılıkla dengeli.")

st.markdown("---")
st.caption("AgroSpectra · Modül 1 Teknik MVP · sentetik veri + scikit-learn")
