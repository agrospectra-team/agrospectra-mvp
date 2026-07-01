"""
AgroSpectra · Synthetic Field Data Pipeline
===========================================

Real-time soil analysis (FTIR/RAMAN) is expensive and lab-dependent, so for the
MVP we generate a synthetic dataset that SIMULATES the strawberry fields in
Hüyük. The data is not made up; it is derived with a physical model based on the
measured relationships from the Project Brief and the literature:

  - Microplastic accumulation increases with years of plastic mulch use.
    (Uyaroğlu & Tokalıoğlu: 5 years ≈ 75 particles/kg, 14 years ≈ 377 particles/kg)
  - Microplastic reduces soil water-retention capacity by 20-25% and speeds up
    evaporation via vertical micro-channels → farmers over-irrigate by 20-30%.
    (de Souza Machado et al., 2019)
  - The effect is stronger in clay soil (Hüyük); organic matter mitigates it.
  - Crop water demand (ETc) depends on temperature, humidity, wind, solar and rain.

Target variable (the model will predict this):
    irrigation_need_m3_ha  →  water actually needed in a season (m³/ha)

For each field a 'current_use_m3_ha' value is also produced — how much the farmer
applies TODAY (usually too much); the recommendation report computes savings from it.
"""

import numpy as np
import pandas as pd

# Crop coefficient for strawberry (FAO-56), season average.
KC_STRAWBERRY = 0.85


def _microplastic_from_mulch(mulch_years, rng):
    """Microplastic density (particles/kg) from years of mulch use.

    A linear slope is derived from the two measurements in the Brief
    (5 years → 75.5, 14 years → 377.3): ~33.5 particles/kg/year, plus field noise.
    """
    base = 33.5 * mulch_years - 92.0
    noise = rng.normal(0, 20, size=len(mulch_years))
    return np.clip(base + noise, 5, None)


def _reference_et(temp_c, humidity_pct, wind_ms, solar_mj):
    """Simplified reference evapotranspiration, ET0 (mm/day).

    A transparent, MVP-level approximation of Penman-Monteith: temperature and
    solar radiation increase it, humidity lowers it, wind increases it.
    """
    return 1.2 + 0.14 * temp_c - 0.02 * humidity_pct + 0.25 * wind_ms + 0.05 * solar_mj


def generate(n_fields=120, seasons=3, seed=42):
    """Generate synthetic field-season records and return a DataFrame.

    n_fields fields × seasons seasons = total observations. Each field's clay
    content, organic matter and mulch history stay fixed; weather and satellite
    soil-moisture data vary from season to season.
    """
    rng = np.random.default_rng(seed)

    # --- Per-field (time-invariant) features ---
    field_ids = np.arange(1, n_fields + 1)
    clay = rng.uniform(28, 55, n_fields)            # Hüyük clay soil (%)
    organic = rng.uniform(0.6, 3.5, n_fields)       # organic matter (%)
    mulch_base = rng.integers(0, 16, n_fields)      # years of mulch use

    rows = []
    for s in range(seasons):
        # Mulch ages one more year each season
        mulch_years = mulch_base + s
        microplastic = _microplastic_from_mulch(mulch_years, rng)

        # --- Seasonal weather / satellite data ---
        season_days = rng.integers(120, 181, n_fields)         # strawberry season
        temp_c = rng.uniform(18, 32, n_fields)                 # mean temperature
        humidity = rng.uniform(30, 75, n_fields)               # relative humidity (%)
        wind = rng.uniform(0.5, 5.0, n_fields)                 # wind (m/s)
        solar = rng.uniform(12, 28, n_fields)                  # solar radiation (MJ/m²)
        rain = rng.uniform(50, 300, n_fields)                  # seasonal rainfall (mm)
        soil_moisture = rng.uniform(8, 35, n_fields)           # satellite moisture SMAP (%)

        # --- Physical target model ---
        et0 = _reference_et(temp_c, humidity, wind, solar)     # mm/day
        etc_mm = et0 * KC_STRAWBERRY * season_days             # crop water demand
        gross_mm = np.maximum(0, etc_mm - 0.75 * rain)         # subtract effective rain

        # Extra water need from microplastic (retention loss + faster evaporation)
        mp_penalty = np.clip(0.25 * (microplastic / 377.0), 0, 0.30)
        # Clay × microplastic: pore-structure damage is worse in clay soil
        clay_mp = 0.10 * (clay / 55.0) * (microplastic / 377.0)
        # Organic matter improves retention (lowers the need)
        om_relief = np.clip(0.04 * organic, 0, 0.15)
        # The higher the current soil moisture, the less irrigation is needed
        sm_relief = 0.4 * (soil_moisture / 100.0)

        adj = 1 + mp_penalty + clay_mp - om_relief
        need_mm = gross_mm * adj * (1 - sm_relief)
        need_m3_ha = need_mm * 10.0                            # 1 mm = 10 m³/ha
        need_m3_ha = np.maximum(500, need_m3_ha + rng.normal(0, 200, n_fields))

        # Farmer's current application: 15-35% above the need (buffer + ALS habit)
        over_factor = rng.uniform(1.15, 1.35, n_fields)
        current_use = need_m3_ha * over_factor

        for i in range(n_fields):
            rows.append({
                "field_id": int(field_ids[i]),
                "season": s + 1,
                "mulch_years": int(mulch_years[i]),
                "microplastic_pe_kg": round(float(microplastic[i]), 1),
                "clay_pct": round(float(clay[i]), 1),
                "organic_matter_pct": round(float(organic[i]), 2),
                "soil_moisture_pct": round(float(soil_moisture[i]), 1),
                "temp_c": round(float(temp_c[i]), 1),
                "humidity_pct": round(float(humidity[i]), 1),
                "wind_ms": round(float(wind[i]), 1),
                "solar_mj": round(float(solar[i]), 1),
                "rain_mm": round(float(rain[i]), 1),
                "season_days": int(season_days[i]),
                "current_use_m3_ha": round(float(current_use[i]), 1),
                "irrigation_need_m3_ha": round(float(need_m3_ha[i]), 1),
            })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = generate()
    out = "data/fields.csv"
    df.to_csv(out, index=False)
    print(f"[data] {len(df)} field-season records generated → {out}")
    print(df.head().to_string(index=False))
    print("\nSummary statistics (target variable, m³/ha):")
    print(df["irrigation_need_m3_ha"].describe().round(1).to_string())
