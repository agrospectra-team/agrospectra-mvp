"""
AgroSpectra · Machine Learning Model (Irrigation-Need Regression)
=================================================================

Trains a regression model that predicts the seasonal irrigation need (m³/ha) of a
strawberry field from the synthetic field data.

The Brief suggests Random Forest and XGBoost. To keep the MVP lightweight with no
extra dependency, we compare two scikit-learn models:
  - RandomForestRegressor
  - HistGradientBoostingRegressor (XGBoost-style gradient boosting)
The one with the lower MAE is selected and saved.

Main output: the model's ERROR MARGIN = Mean Absolute Error (MAE), in m³/ha.
"""

import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
import joblib

# Features the model uses. Note: current_use_m3_ha is DELIBERATELY excluded —
# it is the farmer's behaviour, not something the model should predict.
FEATURES = [
    "mulch_years",
    "microplastic_pe_kg",
    "clay_pct",
    "organic_matter_pct",
    "soil_moisture_pct",
    "temp_c",
    "humidity_pct",
    "wind_ms",
    "solar_mj",
    "rain_mm",
    "season_days",
]
TARGET = "irrigation_need_m3_ha"


def train_from_df(df, verbose=True):
    """Train the model from a DataFrame; return (model, metrics).

    Does no file I/O — used by both the CLI and the web interface.
    """
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    candidates = {
        "RandomForest": RandomForestRegressor(
            n_estimators=300, max_depth=None, random_state=42, n_jobs=-1
        ),
        "GradientBoosting": HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, random_state=42
        ),
    }

    results = {}
    fitted = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, pred)
        r2 = r2_score(y_test, pred)
        results[name] = {"mae_m3_ha": round(float(mae), 1), "r2": round(float(r2), 4)}
        fitted[name] = model
        if verbose:
            print(f"[model] {name:18s}  MAE = {mae:8.1f} m³/ha   R² = {r2:.4f}")

    # Pick the model with the lowest MAE
    best_name = min(results, key=lambda k: results[k]["mae_m3_ha"])
    best_model = fitted[best_name]
    best_mae = results[best_name]["mae_m3_ha"]

    # Put the error margin in context: what percentage of the average need is it?
    mean_need = float(y.mean())
    mae_pct = round(100 * best_mae / mean_need, 1)

    # Feature importances (which input affects the prediction most).
    # Permutation importance works for any model (HistGradientBoosting has no
    # built-in feature_importances_ attribute), so we use it.
    perm = permutation_importance(
        best_model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1
    )
    importances = sorted(
        zip(FEATURES, perm.importances_mean),
        key=lambda kv: kv[1], reverse=True
    )

    if verbose:
        print(f"\n[select] Best model: {best_name}")
        print(f"[result] ERROR MARGIN (MAE) = {best_mae} m³/ha "
              f"(~{mae_pct}% of the average need)")
        print("\n[importance] Top 5 features (permutation importance):")
        for feat, imp in importances[:5]:
            print(f"        {feat:22s} {imp:.3f}")

    metrics = {
        "best_model": best_name,
        "mae_m3_ha": best_mae,
        "mae_pct_of_mean": mae_pct,
        "mean_need_m3_ha": round(mean_need, 1),
        "all_models": results,
        "feature_importance": [
            {"feature": f, "importance": round(float(i), 4)} for f, i in importances
        ],
    }
    return best_model, metrics


def train(data_path="data/fields.csv", model_out="outputs/model.joblib",
          metrics_out="outputs/metrics.json"):
    df = pd.read_csv(data_path)
    best_model, metrics = train_from_df(df)

    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    joblib.dump({"model": best_model, "features": FEATURES, "target": TARGET}, model_out)
    with open(metrics_out, "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"\n[save] Model → {model_out}")
    print(f"[save] Metrics → {metrics_out}")
    return metrics


if __name__ == "__main__":
    train()
