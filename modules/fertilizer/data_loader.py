"""
Module 2 — Fertilizer Recommendation
Step 1: Data Loading & Inspection

Dataset: Fertilizer Prediction Dataset from Kaggle
  → 1,500+ rows
  → Features: Temparature, Humidity, Moisture, Soil Type,
               Crop Type, Nitrogen, Potassium, Phosphorous
  → Target: Fertilizer Name (7 classes)

Download from:
  kaggle.com/datasets/gdabhishek/fertilizer-prediction

Place file at:
  data/fertilizer_prediction.csv

How to run:
  python modules/fertilizer/data_loader.py
"""

import pandas as pd
import os


EXPECTED_COLUMNS = [
    'Temparature', 'Humidity', 'Moisture',
    'Soil Type', 'Crop Type',
    'Nitrogen', 'Potassium', 'Phosphorous',
    'Fertilizer Name'
]

CSV_PATH = 'data/fertilizer_prediction.csv'


def load_and_inspect(csv_path: str = CSV_PATH) -> pd.DataFrame:
    """
    Loads the fertilizer dataset and prints full diagnostic.
    Returns the raw dataframe.
    """

    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"\n[ERROR] Dataset not found: {csv_path}\n"
            f"  → Download: kaggle.com/datasets/gdabhishek/fertilizer-prediction\n"
            f"  → Place file at: data/fertilizer_prediction.csv\n"
        )

    df = pd.read_csv(csv_path)

    # Some Kaggle versions have slight column name differences — normalize
    df.columns = df.columns.str.strip()

    print("=" * 58)
    print("  MODULE 2 — FERTILIZER DATA INSPECTION REPORT")
    print("=" * 58)

    print(f"\n[1] Shape: {df.shape[0]} rows × {df.shape[1]} columns")

    print("\n[2] Columns and Data Types:")
    for col in df.columns:
        dtype  = str(df[col].dtype)
        sample = str(df[col].iloc[0]) if len(df) > 0 else 'N/A'
        print(f"    {col:<22} dtype={dtype:<10}  sample={sample}")

    print("\n[3] First 5 Rows:")
    print(df.head().to_string(index=False))

    print("\n[4] Numeric Feature Statistics:")
    numeric_df = df.select_dtypes(include='number')
    print(numeric_df.describe().round(2).to_string())

    missing = df.isnull().sum()
    print(f"\n[5] Missing Values:")
    if missing.sum() == 0:
        print("    None found — clean dataset!")
    else:
        print(missing[missing > 0].to_string())

    dups = df.duplicated().sum()
    print(f"\n[6] Duplicate Rows: {dups}")

    # Categorical feature unique values
    cat_cols = df.select_dtypes(include='object').columns.tolist()
    print(f"\n[7] Categorical Features ({len(cat_cols)} columns):")
    for col in cat_cols:
        unique = df[col].unique().tolist()
        print(f"    {col:<22} → {len(unique)} values: {unique}")

    print(f"\n[8] Target — Fertilizer Class Distribution:")
    if 'Fertilizer Name' in df.columns:
        counts = df['Fertilizer Name'].value_counts()
        for fert, count in counts.items():
            bar = '█' * (count // 10)
            print(f"    {fert:<30} {count:>5}  {bar}")

    print("\n" + "=" * 58)
    print("  Inspection complete. Proceed to preprocessing.")
    print("=" * 58)

    return df


if __name__ == '__main__':
    df = load_and_inspect()