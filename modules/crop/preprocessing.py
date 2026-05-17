"""
Module 1 — Crop Recommendation
Step 2: Data Preprocessing Pipeline

What this file does (in order):
  1. Remove duplicate rows
  2. Fill missing values with column median
  3. Detect & cap outliers using IQR method
  4. Encode string labels → integers (LabelEncoder)
  5. Normalize features with StandardScaler
  6. Train/test split (80/20, stratified)
  7. Save scaler + label encoder as .pkl files

How to run:
  python modules/crop/preprocessing.py

Output files saved:
  models/crop_scaler.pkl
  models/label_encoder.pkl
"""

import os
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split


# ── Feature column names ──────────────────────────────────────────────────────
FEATURE_COLS = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
TARGET_COL   = 'label'
CSV_PATH     = 'data/crop_recommendation.csv'
SCALER_PATH  = 'models/crop_scaler.pkl'
ENCODER_PATH = 'models/label_encoder.pkl'


def preprocess(csv_path: str = CSV_PATH):
    """
    Full preprocessing pipeline for the crop recommendation dataset.

    Args:
        csv_path: Path to the raw CSV file.

    Returns:
        X_train, X_test  (np.ndarray): Scaled feature arrays
        y_train, y_test  (np.ndarray): Encoded label arrays
        le               (LabelEncoder): Fitted encoder to decode predictions later
    """

    os.makedirs('models', exist_ok=True)

    df = pd.read_csv(csv_path)
    print(f"Loaded dataset: {df.shape[0]} rows × {df.shape[1]} columns")

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 1 — Remove duplicate rows
    # Why: Duplicates make the model over-confident on repeated samples
    # ─────────────────────────────────────────────────────────────────────────
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    print(f"[Step 1] Removed {removed} duplicate rows  "
          f"→ {len(df)} rows remaining")

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 2 — Handle missing values
    # Strategy: median imputation (robust to outliers, better than mean)
    # ─────────────────────────────────────────────────────────────────────────
    missing_before = df[FEATURE_COLS].isnull().sum().sum()
    for col in FEATURE_COLS:
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)   # Fixed: no inplace on chained access
    print(f"[Step 2] Filled {missing_before} missing values with column medians")

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 3 — Outlier detection & capping (IQR method)
    # Why cap instead of remove: keeps dataset size; just limits extreme values
    # IQR rule: values below Q1-1.5*IQR or above Q3+1.5*IQR are outliers
    # ─────────────────────────────────────────────────────────────────────────
    print("[Step 3] Outlier detection (IQR):")
    for col in FEATURE_COLS:
        Q1  = df[col].quantile(0.25)
        Q3  = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        n_outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        df[col] = df[col].clip(lower, upper)
        print(f"  {col:<15} → {n_outliers:>3} outliers capped  "
              f"[{lower:.2f}, {upper:.2f}]")

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 4 — Encode target labels
    # LabelEncoder converts strings → integers: apple→0, banana→1, etc.
    # We save the encoder so Streamlit can reverse it (predict_crop → 'rice')
    # ─────────────────────────────────────────────────────────────────────────
    le = LabelEncoder()
    y  = le.fit_transform(df[TARGET_COL])
    joblib.dump(le, ENCODER_PATH)
    print(f"\n[Step 4] Encoded {len(le.classes_)} crop classes")
    print(f"  Classes: {list(le.classes_)}")
    print(f"  Saved → {ENCODER_PATH}")

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 5 — Feature matrix
    # ─────────────────────────────────────────────────────────────────────────
    X = df[FEATURE_COLS].values

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 6 — Normalize with StandardScaler
    # Transforms each feature to mean=0, std=1
    # CRITICAL: fit ONLY on training data to prevent data leakage
    # We do the split first, then fit the scaler on X_train
    # ─────────────────────────────────────────────────────────────────────────
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,     # 80% train, 20% test
        random_state=42,   # Fixed seed for reproducibility
        stratify=y         # Each class equally represented in both splits
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)   # Fit + transform train
    X_test  = scaler.transform(X_test_raw)         # Transform test ONLY (no fit!)
    joblib.dump(scaler, SCALER_PATH)

    print(f"\n[Step 5] StandardScaler applied  → Saved: {SCALER_PATH}")
    print(f"\n[Step 6] Train/Test Split (stratified, random_state=42):")
    print(f"  Training set : {X_train.shape[0]} samples")
    print(f"  Test set     : {X_test.shape[0]}  samples")

    print("\n✓ Preprocessing complete. Ready for model training.")
    return X_train, X_test, y_train, y_test, le


if __name__ == '__main__':
    preprocess()