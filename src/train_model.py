"""
AgroSpectra · Makine Öğrenmesi Modeli (Sulama İhtiyacı Regresyonu)
==================================================================

Sentetik tarla verisinden, bir çilek tarlasının sezonluk sulama ihtiyacını
(m³/ha) tahmin eden bir regresyon modeli eğitir.

Brief'te Random Forest ve XGBoost öneriliyor. MVP'yi hafif tutmak için ek
bağımlılık olmadan iki scikit-learn modeli karşılaştırıyoruz:
  - RandomForestRegressor
  - HistGradientBoostingRegressor (XGBoost benzeri gradient boosting)
MAE'si düşük olan model seçilir ve kaydedilir.

Ana çıktı: modelin HATA PAYI = Ortalama Mutlak Hata (MAE), m³/ha cinsinden.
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

# Modelin kullanacağı özellikler. Not: current_use_m3_ha KASTEN dışarıda —
# o çiftçinin davranışı, modelin tahmin etmesi gereken değil.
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
    """Bir DataFrame'den modeli eğitir; (model, metrics) döndürür.

    Dosya okuma/yazma yapmaz — hem CLI hem de web arayüzü bunu kullanır.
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

    # MAE'si en düşük modeli seç
    best_name = min(results, key=lambda k: results[k]["mae_m3_ha"])
    best_model = fitted[best_name]
    best_mae = results[best_name]["mae_m3_ha"]

    # Hata payını bağlamlandır: ortalama ihtiyacın yüzde kaçı?
    mean_need = float(y.mean())
    mae_pct = round(100 * best_mae / mean_need, 1)

    # Özellik önemleri (hangi girdi tahmini en çok etkiliyor).
    # Permütasyon önemi her model için çalışır (GradientBoosting'in yerleşik
    # feature_importances_ özelliği yoktur), bu yüzden onu kullanıyoruz.
    perm = permutation_importance(
        best_model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1
    )
    importances = sorted(
        zip(FEATURES, perm.importances_mean),
        key=lambda kv: kv[1], reverse=True
    )

    if verbose:
        print(f"\n[seçim] En iyi model: {best_name}")
        print(f"[sonuç] HATA PAYI (MAE) = {best_mae} m³/ha "
              f"(ortalama ihtiyacın ~%{mae_pct}'i)")
        print("\n[önem] En etkili 5 özellik (permütasyon önemi):")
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

    print(f"\n[kayıt] Model → {model_out}")
    print(f"[kayıt] Metrikler → {metrics_out}")
    return metrics


if __name__ == "__main__":
    train()
