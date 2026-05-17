"""
Module 2 — Fertilizer Recommendation
Step 2: Data Preprocessing Pipeline

What this file does (in order):
  1. Remove duplicates
  2. Handle missing values (median for numeric, mode for categorical)
  3. Detect & cap outliers (IQR method)
  4. Encode CATEGORICAL features:
       - Soil Type  → LabelEncoder (5 soil types)
       - Crop Type  → LabelEncoder (11 crop types)
  5. Encode target: Fertilizer Name → integer (7 classes)
  6. Handle class imbalance with SMOTE (if needed)
  7. Normalize numeric features with StandardScaler
  8. Train/test split 80/20 stratified

Output files saved:
  models/fertilizer_scaler.pkl
  models/fertilizer_soil_encoder.pkl
  models/fertilizer_crop_encoder.pkl
  models/fertilizer_label_encoder.pkl

How to run:
  python modules/fertilizer/preprocessing.py
"""

import os
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

# SMOTE: Synthetic Minority Over-sampling Technique
# Creates synthetic samples for under-represented classes
# Install: pip install imbalanced-learn
from imblearn.over_sampling import SMOTE

# ── Config ────────────────────────────────────────────────────────────────────
CSV_PATH          = 'data/fertilizer_prediction.csv'
NUMERIC_COLS      = ['Temparature', 'Humidity', 'Moisture',
                     'Nitrogen', 'Potassium', 'Phosphorous']
CATEGORICAL_COLS  = ['Soil Type', 'Crop Type']
TARGET_COL        = 'Fertilizer Name'

SCALER_PATH       = 'models/fertilizer_scaler.pkl'
SOIL_ENC_PATH     = 'models/fertilizer_soil_encoder.pkl'
CROP_ENC_PATH     = 'models/fertilizer_crop_encoder.pkl'
LABEL_ENC_PATH    = 'models/fertilizer_label_encoder.pkl'


def preprocess(csv_path: str = CSV_PATH):
    """
    Full preprocessing pipeline for Module 2.

    Returns:
        X_train, X_test  (np.ndarray): Scaled + balanced feature arrays
        y_train, y_test  (np.ndarray): Encoded label arrays
        label_enc        (LabelEncoder): To decode fertilizer predictions
    """

    os.makedirs('models', exist_ok=True)

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()   # Remove accidental whitespace
    print(f"Loaded: {df.shape[0]} rows × {df.shape[1]} columns")

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 1 — Remove duplicates
    # ─────────────────────────────────────────────────────────────────────────
    before = len(df)
    df = df.drop_duplicates()
    print(f"[Step 1] Removed {before - len(df)} duplicate rows")

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 2 — Handle missing values
    # Numeric columns → fill with median
    # Categorical columns → fill with mode (most frequent value)
    # ─────────────────────────────────────────────────────────────────────────
    for col in NUMERIC_COLS:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())

    for col in CATEGORICAL_COLS + [TARGET_COL]:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].mode()[0])

    print(f"[Step 2] Missing values handled  "
          f"(remaining: {df.isnull().sum().sum()})")

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 3 — Outlier detection & capping (IQR on numeric columns)
    # ─────────────────────────────────────────────────────────────────────────
    print("[Step 3] Outlier capping (IQR):")
    for col in NUMERIC_COLS:
        Q1    = df[col].quantile(0.25)
        Q3    = df[col].quantile(0.75)
        IQR   = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        n_out = ((df[col] < lower) | (df[col] > upper)).sum()
        df[col] = df[col].clip(lower, upper)
        print(f"  {col:<15} → {n_out:>3} outliers capped")

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 4 — Encode CATEGORICAL features with LabelEncoder
    #
    # Why LabelEncoder here (not OneHotEncoder)?
    #   - Soil Type has 5 ordinal-ish categories
    #   - Crop Type has ~11 categories
    #   - Tree-based models (RF, GBM) handle integer labels well
    #   - OneHotEncoder would add too many sparse columns
    #
    # Each encoder is saved separately so Streamlit can:
    #   a) Show the original string labels in dropdowns
    #   b) Transform user selection before prediction
    # ─────────────────────────────────────────────────────────────────────────
    soil_enc = LabelEncoder()
    crop_enc = LabelEncoder()

    df['Soil Type Encoded'] = soil_enc.fit_transform(df['Soil Type'])
    df['Crop Type Encoded'] = crop_enc.fit_transform(df['Crop Type'])

    joblib.dump(soil_enc, SOIL_ENC_PATH)
    joblib.dump(crop_enc, CROP_ENC_PATH)

    print(f"\n[Step 4] Categorical encoding:")
    print(f"  Soil Type classes ({len(soil_enc.classes_)}): {list(soil_enc.classes_)}")
    print(f"  Crop Type classes ({len(crop_enc.classes_)}): {list(crop_enc.classes_)}")

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 5 — Encode target label (Fertilizer Name → integer)
    # ─────────────────────────────────────────────────────────────────────────
    label_enc = LabelEncoder()
    y = label_enc.fit_transform(df[TARGET_COL])
    joblib.dump(label_enc, LABEL_ENC_PATH)

    print(f"\n[Step 5] Target encoding:")
    print(f"  Fertilizer classes ({len(label_enc.classes_)}): {list(label_enc.classes_)}")

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 6 — Build final feature matrix
    # Use encoded versions of categorical columns
    # ─────────────────────────────────────────────────────────────────────────
    FINAL_FEATURES = NUMERIC_COLS + ['Soil Type Encoded', 'Crop Type Encoded']
    X = df[FINAL_FEATURES].values

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 7 — Train/test split BEFORE SMOTE
    # IMPORTANT: Apply SMOTE only on training data, never test data
    # Applying SMOTE on full data → data leakage (synthetic test samples)
    # ─────────────────────────────────────────────────────────────────────────
    X_train_raw, X_test_raw, y_train_raw, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 8 — Check class imbalance then apply SMOTE if needed
    #
    # SMOTE (Synthetic Minority Over-sampling Technique):
    #   - Finds k nearest neighbors for minority class samples
    #   - Creates NEW synthetic samples along the line between them
    #   - Result: balanced class distribution
    #   - Only applied to training set
    # ─────────────────────────────────────────────────────────────────────────
    unique, counts = np.unique(y_train_raw, return_counts=True)
    min_count = counts.min()
    max_count = counts.max()
    imbalance_ratio = max_count / min_count

    print(f"\n[Step 6] Class imbalance check:")
    print(f"  Min class size: {min_count}  Max: {max_count}  "
          f"Ratio: {imbalance_ratio:.2f}x")

    if imbalance_ratio > 1.5:
        print(f"  → Imbalance detected (ratio > 1.5). Applying SMOTE...")
        # k_neighbors must be < smallest class count
        k = min(5, min_count - 1) if min_count > 1 else 1
        smote = SMOTE(random_state=42, k_neighbors=k)
        X_train_bal, y_train_bal = smote.fit_resample(X_train_raw, y_train_raw)
        print(f"  → After SMOTE: {X_train_raw.shape[0]} → "
              f"{X_train_bal.shape[0]} training samples")
    else:
        print(f"  → Classes balanced enough. Skipping SMOTE.")
        X_train_bal, y_train_bal = X_train_raw, y_train_raw

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 9 — Normalize with StandardScaler (fit only on training data)
    # ─────────────────────────────────────────────────────────────────────────
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train_bal)
    X_test  = scaler.transform(X_test_raw)
    joblib.dump(scaler, SCALER_PATH)

    print(f"\n[Step 7] Normalization complete. Saved → {SCALER_PATH}")
    print(f"\n[Split Summary]")
    print(f"  Training set : {X_train.shape[0]} samples (after SMOTE if applied)")
    print(f"  Test set     : {X_test.shape[0]}  samples (original, unbalanced)")
    print("\n✓ Preprocessing complete. Ready for Module 2 training.")

    return X_train, X_test, y_train_bal, y_test, label_enc


if __name__ == '__main__':
    preprocess()