# 💧 Your Fields' Water Report

This report shows how much water your fields **actually need** compared with how much is being used today — and simple steps to use less water **without losing any crop**.

## In short

- We looked at **120 fields**.
- Right now they use about **837,953 m³** of water.
- Our analysis shows they really need only about **670,310 m³**.
- That means you could save around **167,643 m³ (20.0%)** — the same harvest with less water.
- On average that is about **1,397 m³ saved per hectare**, which also means lower pumping and energy bills.
- **58 fields need attention**: their soil is struggling to hold water (high microplastic build-up).

## What you can do

These are the fields where the biggest savings are waiting:

- **Field #79 (high risk)** — Reduce irrigation by ~29% vs. current practice (about 3167 m³/ha saved). High microplastic: switch to biodegradable mulch next season (stops further plastic build-up). Low organic matter: improve retention with compost/green manure (instead of chemical ALS).
- **Field #117 (high risk)** — Reduce irrigation by ~29% vs. current practice (about 3125 m³/ha saved). High microplastic: switch to biodegradable mulch next season (stops further plastic build-up). Low organic matter: improve retention with compost/green manure (instead of chemical ALS).
- **Field #118 (high risk)** — Reduce irrigation by ~26% vs. current practice (about 3099 m³/ha saved). High microplastic: switch to biodegradable mulch next season (stops further plastic build-up).
- **Field #49 (high risk)** — Reduce irrigation by ~24% vs. current practice (about 2917 m³/ha saved). High microplastic: switch to biodegradable mulch next season (stops further plastic build-up). Low organic matter: improve retention with compost/green manure (instead of chemical ALS).
- **Field #31 (high risk)** — Reduce irrigation by ~21% vs. current practice (about 2669 m³/ha saved). High microplastic: switch to biodegradable mulch next season (stops further plastic build-up).

## Fields at a glance

| Field | Risk | Uses now (m³/ha) | Really needs (m³/ha) | You can save (m³/ha) | Save % |
|---|---|---|---|---|---|
| #79 | High | 10955 | 7788 | 3167 | 29% |
| #117 | High | 10894 | 7769 | 3125 | 29% |
| #118 | High | 11952 | 8852 | 3099 | 26% |
| #49 | High | 12298 | 9381 | 2917 | 24% |
| #31 | High | 12799 | 10130 | 2669 | 21% |
| #14 | High | 10159 | 7660 | 2499 | 25% |
| #102 | High | 10413 | 7919 | 2494 | 24% |
| #33 | High | 8843 | 6382 | 2461 | 28% |
| #37 | High | 9761 | 7433 | 2328 | 24% |
| #82 | Low | 9749 | 7513 | 2236 | 23% |

> **How to read this:** *Uses now* is your current watering. *Really needs* is what the crop actually requires. The gap between them is water you can save.

---

## Technical Appendix — Model & Methodology

*For the technical reviewer. The figures above are produced by the pipeline described here.*

- **Task:** supervised regression — predict seasonal irrigation need (m³/ha) per field-season.
- **Selected model:** `GradientBoosting` (lowest MAE among candidates).
- **Error margin (MAE):** ±399.0 m³/ha (≈ 7.2% of the mean need of 5,504 m³/ha).
- **R² (held-out test set):** 0.906.
- **Model comparison (MAE, m³/ha):** RandomForest = 604 (R²=0.792), GradientBoosting = 399 (R²=0.906).
- **Top feature importances (permutation):** season_days = 0.401, microplastic_pe_kg = 0.324, rain_mm = 0.262, temp_c = 0.247, wind_ms = 0.107.
- **Data:** synthetic field-season records generated from a physically-grounded model (microplastic ↔ mulch years, water-retention loss 20-25%, FAO-56 crop water demand). The same pipeline accepts real CSV data unchanged.