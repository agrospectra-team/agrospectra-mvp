"""
AgroSpectra MVP · Uçtan Uca Çalıştırıcı
=======================================
Tek komutla tüm hattı çalıştırır:
    1) Sentetik tarla verisi üret
    2) Modeli eğit ve MAE (hata payı) raporla
    3) Tavsiye raporunu üret

Kullanım:
    python run.py
"""

import sys
import os

# src/ klasörünü import yoluna ekle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from generate_data import generate
from train_model import train
from recommend import recommend


def main():
    print("=" * 60)
    print("AgroSpectra MVP — Sulama İhtiyacı Tahmin Hattı")
    print("=" * 60)

    print("\n[1/3] Sentetik tarla verisi üretiliyor...")
    df = generate()
    df.to_csv("data/fields.csv", index=False)
    print(f"      {len(df)} tarla-sezon kaydı → data/fields.csv")

    print("\n[2/3] Model eğitiliyor...")
    train()

    print("\n[3/3] Tavsiye raporu üretiliyor...")
    recommend()

    print("\n" + "=" * 60)
    print("Bitti. Çıktılar: outputs/metrics.json, "
          "outputs/recommendations.csv, outputs/report.md")
    print("=" * 60)


if __name__ == "__main__":
    main()
