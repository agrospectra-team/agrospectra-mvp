"""
AgroSpectra · Tavsiye Raporu Üretici
====================================

Eğitilmiş modeli kullanarak her tarla için çiftçiye dönük, uygulanabilir bir
sulama tavsiyesi üretir:

  1. Tarlanın GERÇEK su ihtiyacını tahmin eder (model).
  2. Çiftçinin BUGÜN uyguladığı miktarla karşılaştırır → su tasarrufu.
  3. Mikroplastik düzeyine göre risk sınıfı ve müdahale önerileri verir
     (biyobozunur malç, organik madde, sulama sıklığını azaltma).
  4. Tahmini modelin HATA PAYI (± MAE) ile birlikte sunar.

Çıktılar:
  - outputs/recommendations.csv   (tüm tarlalar, makineyle işlenebilir)
  - outputs/report.md             (okunabilir özet + en riskli tarlalar)
"""

import json

import pandas as pd
import joblib


def _risk_level(mp):
    """Mikroplastik yoğunluğuna (partikül/kg) göre risk sınıfı."""
    if mp < 100:
        return "Düşük"
    if mp < 220:
        return "Orta"
    return "Yüksek"


def _actions(row):
    """Tarlanın durumuna göre somut, uygulanabilir öneriler."""
    acts = []
    saving_pct = row["saving_pct"]
    if saving_pct >= 5:
        acts.append(
            f"Sulamayı mevcut uygulamadan ~%{saving_pct:.0f} azaltın "
            f"(yaklaşık {row['saving_m3_ha']:.0f} m³/ha tasarruf)."
        )
    if row["microplastic_pe_kg"] >= 220:
        acts.append("Yüksek mikroplastik: yeni sezonda biyobozunur malça geçin "
                    "(plastik birikimini durdurur).")
    elif row["microplastic_pe_kg"] >= 100:
        acts.append("Orta mikroplastik: malç filmini sezon sonunda toplayıp "
                    "geri dönüşüme verin.")
    if row["organic_matter_pct"] < 2.0:
        acts.append("Organik madde düşük: kompost/yeşil gübre ile su tutmayı "
                    "artırın (kimyasal ALS yerine).")
    if not acts:
        acts.append("Mevcut sulama planı dengeli; izlemeye devam edin.")
    return " ".join(acts)


REPORT_COLS = [
    "field_id", "risk", "microplastic_pe_kg", "organic_matter_pct",
    "current_use_m3_ha", "predicted_need_m3_ha", "saving_m3_ha",
    "saving_pct", "recommendation",
]


def build_recommendations(df, model, features):
    """Modeli kullanarak her tarla için tahmin + tasarruf + tavsiye üretir.

    Dosya okuma/yazma yapmaz; zenginleştirilmiş DataFrame döndürür.
    """
    # Her tarladan en güncel sezonu al (çiftçiye tek, güncel tavsiye)
    df = df.sort_values("season").groupby("field_id").tail(1).reset_index(drop=True)

    df["predicted_need_m3_ha"] = model.predict(df[features]).round(1)
    df["saving_m3_ha"] = (df["current_use_m3_ha"] - df["predicted_need_m3_ha"]).round(1)
    df["saving_m3_ha"] = df["saving_m3_ha"].clip(lower=0)
    df["saving_pct"] = (100 * df["saving_m3_ha"] / df["current_use_m3_ha"]).round(1)
    df["risk"] = df["microplastic_pe_kg"].apply(_risk_level)
    df["recommendation"] = df.apply(_actions, axis=1)
    return df


def summarize(df):
    """Toplu tasarruf özetini sözlük olarak döndürür."""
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
    """Okunabilir markdown raporunu metin olarak üretir."""
    mae = metrics["mae_m3_ha"]
    s = summarize(df)
    total_current = s["total_current_m3"]
    total_pred = s["total_pred_m3"]
    total_saving = s["total_saving_m3"]
    avg_saving_pct = s["avg_saving_pct"]
    avg_saving_ha = s["avg_saving_ha"]

    top = df.sort_values("saving_m3_ha", ascending=False).head(10)
    lines = []
    lines.append("# AgroSpectra · Sulama Tavsiye Raporu\n")
    lines.append(f"_Model: {metrics['best_model']} · "
                 f"Hata payı (MAE): ±{mae} m³/ha_\n")
    lines.append("## Genel Özet\n")
    lines.append(f"- Analiz edilen tarla sayısı: **{len(df)}**")
    lines.append(f"- Çiftçilerin mevcut toplam su kullanımı: "
                 f"**{total_current:,.0f} m³**")
    lines.append(f"- AI önerilen toplam ihtiyaç: **{total_pred:,.0f} m³**")
    lines.append(f"- Toplam tasarruf potansiyeli: **{total_saving:,.0f} m³ "
                 f"(%{avg_saving_pct})**")
    lines.append(f"- Tarla başına ortalama tasarruf: **~{avg_saving_ha:,.0f} m³/ha**")
    lines.append(f"- Risk dağılımı: " + ", ".join(
        f"{k}: {v}" for k, v in df["risk"].value_counts().items()) + "\n")

    lines.append("## En Yüksek Tasarruf Potansiyeli Olan 10 Tarla\n")
    lines.append("| Tarla | Risk | Mikroplastik (pk/kg) | Mevcut (m³/ha) | "
                 "Önerilen ±MAE (m³/ha) | Tasarruf (m³/ha) | % |")
    lines.append("|---|---|---|---|---|---|---|")
    for _, r in top.iterrows():
        lines.append(
            f"| #{r['field_id']} | {r['risk']} | {r['microplastic_pe_kg']:.0f} | "
            f"{r['current_use_m3_ha']:.0f} | "
            f"{r['predicted_need_m3_ha']:.0f} ± {mae:.0f} | "
            f"{r['saving_m3_ha']:.0f} | %{r['saving_pct']:.0f} |"
        )

    lines.append("\n## Örnek Tarla Tavsiyeleri\n")
    for _, r in top.head(3).iterrows():
        lines.append(f"**Tarla #{r['field_id']} ({r['risk']} risk)** — "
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
    print(f"[tavsiye] {s['n_fields']} tarla için rapor üretildi.")
    print(f"[tavsiye] Toplam su tasarrufu potansiyeli: "
          f"{s['total_saving_m3']:,.0f} m³ (%{s['avg_saving_pct']})")
    print(f"[tavsiye] Tarla başına ortalama: ~{s['avg_saving_ha']:,.0f} m³/ha tasarruf")
    print(f"[kayıt] Tablo → {csv_out}")
    print(f"[kayıt] Rapor → {md_out}")
    return df


if __name__ == "__main__":
    recommend()
