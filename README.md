# AgroSpectra · Technical MVP

A technical MVP that measures **microplastic-driven water-retention loss** in
Hüyük (Konya) strawberry fields and gives the farmer an irrigation recommendation.

Because real-time soil analysis (FTIR/RAMAN) is expensive and lab-dependent, the
MVP has three parts:

1. **Synthetic data pipeline** — simulates fields with a physical model based on
   measured relationships from the literature (`src/generate_data.py`).
2. **Machine learning model** — predicts a field's seasonal irrigation need (m³/ha)
   and reports the **error margin (MAE)** (`src/train_model.py`).
3. **Recommendation report** — compares the prediction with the farmer's current
   use to produce water savings and actionable advice (`src/recommend.py`).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Web Interface (recommended)

To run the whole pipeline from the browser and get the MAE and recommendation
report visually:

```bash
streamlit run app.py
```

On the page, choose the settings on the left and press **Run Pipeline**. Four tabs:
- **📊 Model & Error Margin** — MAE, R², model comparison, feature importances
- **💧 Recommendation Report** — savings summary, field table, CSV/report download
- **📄 Farmer Report (HTML)** — a plain-language, styled report with an embedded
  chart (and a technical appendix at the bottom); downloadable as self-contained HTML
- **🔬 Field Simulator** — single-field "what-if" prediction (raise microplastic and
  watch the effect live)

## Command Line

```bash
python run.py                  # runs the whole pipeline in one command
# or step by step:
python src/generate_data.py    # generates data → data/fields.csv
python src/train_model.py      # trains the model → outputs/metrics.json
python src/recommend.py        # produces the report → outputs/report.md
```

## Outputs

| File | Contents |
|---|---|
| `data/fields.csv` | Synthetic field-season records |
| `outputs/metrics.json` | MAE, R², model comparison, feature importances |
| `outputs/recommendations.csv` | Per-field recommendations (machine-readable) |
| `outputs/report.md` | Plain-language report + technical appendix (markdown) |
| `outputs/report.html` | Styled, self-contained HTML report with an embedded chart |

## Example Results

- **Error margin (MAE): ~399 m³/ha** (~7% of the average need), R² ≈ 0.91
- **Total water savings potential: ~20%** (~1,400 m³/ha per field)
- 2nd most important feature: **microplastic density** — confirms the project's core thesis
- This aligns with the Brief's target of "25% / 1,250 m³ water saved per hectare"

## How Is the Data Generated? (Transparency)

The synthetic data is not random; it is based on measurements from the Brief and
the literature:

- Microplastic accumulation rises with mulch years (5 years ≈ 75, 14 years ≈ 377
  particles/kg — *Uyaroğlu & Tokalıoğlu*).
- Microplastic lowers water-retention capacity by 20-25% and speeds up evaporation
  → 20-30% more irrigation (*de Souza Machado et al., 2019*).
- Crop water demand (ETc) is computed from temperature, humidity, wind, solar and
  rainfall (FAO-56, Kc = 0.85).
- Clay soil intensifies the effect, organic matter mitigates it.

Details are documented with comments in `src/generate_data.py`.

## Notes

- Model: scikit-learn `RandomForest` and `HistGradientBoosting` (XGBoost-style) are
  compared; the one with the lower MAE is selected. No extra dependency needed.
- When real field data (FTIR/spectral measurement + satellite moisture) is collected,
  the same pipeline can be used unchanged by feeding a real CSV instead of
  `generate_data.py`.
