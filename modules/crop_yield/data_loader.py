"""
Module 3 — Crop Yield Prediction
Step 1: Data Loading & Inspection

Dataset: Crop Yield Prediction Dataset from Kaggle
  → 2,000+ rows
  → Features: Crop, Season, State, Area, Annual_Rainfall,
               Fertilizer, Pesticide
  → Target: Production (yield in kg)

Download from:
  kaggle.com/datasets/akshatgupta7/crop-yield-in-indian-states-dataset
  OR
  kaggle.com/datasets/abhinand05/crop-production-in-india

Place file at:
  data/crop_yield.csv

How to run:
  python -m modules.yield.data_loader
"""

import pandas as pd
import os

CSV_PATH = 'data/crop_yield.csv'


def load_and_inspect(csv_path: str = CSV_PATH) -> pd.DataFrame:

    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"\n[ERROR] Dataset not found: {csv_path}\n"
            f"  → Download from Kaggle: 'Crop Yield Prediction Dataset'\n"
            f"  → Place file at: data/crop_yield.csv\n"
        )

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    print("=" * 58)
    print("  MODULE 3 — CROP YIELD DATA INSPECTION REPORT")
    print("=" * 58)

    print(f"\n[1] Shape: {df.shape[0]} rows × {df.shape[1]} columns")

    print("\n[2] Columns and Data Types:")
    for col in df.columns:
        dtype  = str(df[col].dtype)
        n_null = df[col].isnull().sum()
        sample = str(df[col].iloc[0]) if len(df) > 0 else 'N/A'
        print(f"    {col:<25} dtype={dtype:<10} nulls={n_null:<5} sample={sample}")

    print("\n[3] First 5 Rows:")
    print(df.head().to_string(index=False))

    print("\n[4] Numeric Statistics:")
    print(df.describe().round(2).to_string())

    missing = df.isnull().sum()
    print(f"\n[5] Missing Values:")
    if missing.sum() == 0:
        print("    None found!")
    else:
        print(missing[missing > 0].to_string())

    print(f"\n[6] Duplicates: {df.duplicated().sum()}")

    cat_cols = df.select_dtypes(include='object').columns.tolist()
    print(f"\n[7] Categorical Columns:")
    for col in cat_cols:
        unique_vals = df[col].nunique()
        print(f"    {col:<25} → {unique_vals} unique values")
        if unique_vals <= 15:
            print(f"       Values: {sorted(df[col].dropna().unique().tolist())}")

    print("\n" + "=" * 58)
    return df


if __name__ == '__main__':
    load_and_inspect()