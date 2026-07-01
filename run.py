"""
AgroSpectra MVP · End-to-End Runner
===================================
Runs the whole pipeline in one command:
    1) Generate synthetic field data
    2) Train the model and report the MAE (error margin)
    3) Produce the recommendation report

Usage:
    python run.py
"""

import sys
import os

# Add src/ to the import path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from generate_data import generate
from train_model import train
from recommend import recommend


def main():
    print("=" * 60)
    print("AgroSpectra MVP — Irrigation-Need Prediction Pipeline")
    print("=" * 60)

    print("\n[1/3] Generating synthetic field data...")
    df = generate()
    df.to_csv("data/fields.csv", index=False)
    print(f"      {len(df)} field-season records → data/fields.csv")

    print("\n[2/3] Training the model...")
    train()

    print("\n[3/3] Generating the recommendation report...")
    recommend()

    print("\n" + "=" * 60)
    print("Done. Outputs: outputs/metrics.json, "
          "outputs/recommendations.csv, outputs/report.md")
    print("=" * 60)


if __name__ == "__main__":
    main()
