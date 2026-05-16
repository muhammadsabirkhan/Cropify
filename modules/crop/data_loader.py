"""
Module 1 — Crop Recommendation
Step 1: Data Loading & Inspection

Dataset: Crop_recommendation.csv from Kaggle
  → 2,200 rows, 8 columns (7 features + 1 label)
  → 22 crop classes (rice, wheat, mango, cotton, etc.)

How to run:
  python modules/crop/data_loader.py
"""

import pandas as pd
import os


def load_and_inspect(csv_path: str = 'data/crop_recommendation.csv') -> pd.DataFrame:
    """
    Loads the crop recommendation CSV and prints
    a full diagnostic report so you know exactly what you're working with.

    Returns:
        df (pd.DataFrame): Raw loaded dataframe
    """

    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"\n[ERROR] Dataset not found at: {csv_path}\n"
            f"  → Download from: kaggle.com/datasets/atharvaingle/crop-recommendation-dataset\n"
            f"  → Place the CSV file in:  agrismart/data/crop_recommendation.csv\n"
        )

    df = pd.read_csv(csv_path)

    print("=" * 55)
    print("  CROP RECOMMENDATION — DATA INSPECTION REPORT")
    print("=" * 55)

    # ── Basic shape ──────────────────────────────────────
    print(f"\n[1] Shape: {df.shape[0]} rows × {df.shape[1]} columns")

    # ── Column names and types ───────────────────────────
    print("\n[2] Columns and Data Types:")
    for col in df.columns:
        print(f"    {col:<15} {str(df[col].dtype):<10}")

    # ── First 5 rows ─────────────────────────────────────
    print("\n[3] First 5 Rows:")
    print(df.head().to_string(index=False))

    # ── Summary statistics ───────────────────────────────
    print("\n[4] Summary Statistics:")
    print(df.describe().round(2).to_string())

    # ── Missing values ───────────────────────────────────
    missing = df.isnull().sum()
    print(f"\n[5] Missing Values:")
    if missing.sum() == 0:
        print("    None found — dataset is clean!")
    else:
        print(missing[missing > 0])

    # ── Duplicate rows ───────────────────────────────────
    dups = df.duplicated().sum()
    print(f"\n[6] Duplicate Rows: {dups}")

    # ── Target class distribution ────────────────────────
    print("\n[7] Crop Label Counts (22 classes):")
    counts = df['label'].value_counts()
    for crop, count in counts.items():
        bar = '█' * (count // 5)
        print(f"    {crop:<20} {count:>4}  {bar}")

    print("\n" + "=" * 55)
    print("  Inspection complete. Proceed to preprocessing.")
    print("=" * 55)

    return df


if __name__ == '__main__':
    df = load_and_inspect()