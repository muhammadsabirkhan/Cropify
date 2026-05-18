"""
Module 3 — Crop Yield Prediction
Step 2: Data Preprocessing Pipeline

Steps:
  1. Remove duplicates
  2. Handle missing values  ← df[col] = df[col].fillna()  (NO inplace)
  3. Remove zero-area/production rows
  4. Create Yield = Production / Area
  5. Cap yield outliers (IQR)
  6. Log-transform target
  7. Encode categorical features (Crop, Season, State)
  8. Build feature matrix (4-7 cols depending on dataset)
  9. Train/test split
  10. StandardScaler — fit on train only

KEY FIX: Saves yield_feature_cols.pkl so yield_page.py always sends
         the EXACT same number of features the scaler was trained on.

Run with:
  python -m modules.crop_yield.preprocessing
"""

import os
import sys
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

CSV_PATH        = 'data/crop_yield.csv'
SCALER_PATH     = 'models/yield_scaler.pkl'
CROP_ENC_PATH   = 'models/yield_crop_encoder.pkl'
SEASON_ENC_PATH = 'models/yield_season_encoder.pkl'
STATE_ENC_PATH  = 'models/yield_state_encoder.pkl'
FEAT_COLS_PATH  = 'models/yield_feature_cols.pkl'
OPT_DEFAULTS    = 'models/yield_optional_defaults.pkl'


def _detect_columns(df):
    """Auto-detects column names regardless of casing or spacing."""
    cols_lower = {c.lower().strip(): c for c in df.columns}
    col_map = {}
    for key, candidates in {
        'crop':       ['crop', 'crop_type', 'cropname'],
        'season':     ['season', 'kharif_rabi', 'crop_season'],
        'state':      ['state', 'state_name', 'state/ut'],
        'area':       ['area', 'area_hectares', 'area (hectares)'],
        'production': ['production', 'yield', 'output', 'production (tonnes)'],
        'rainfall':   ['annual_rainfall', 'rainfall', 'rain'],
        'fertilizer': ['fertilizer', 'fertilizer_use', 'fertilizers'],
        'pesticide':  ['pesticide', 'pesticide_use', 'pesticides'],
    }.items():
        for cand in candidates:
            if cand in cols_lower:
                col_map[key] = cols_lower[cand]
                break
    return col_map


def preprocess(csv_path=CSV_PATH):
    os.makedirs('models', exist_ok=True)

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    print(f"Loaded: {df.shape[0]} rows x {df.shape[1]} columns")

    col_map = _detect_columns(df)
    rename  = {v: k for k, v in col_map.items() if v != k}
    if rename:
        df = df.rename(columns=rename)

    needed = ['crop', 'season', 'state', 'area', 'production']
    optional = ['rainfall', 'fertilizer', 'pesticide']
    available = [c for c in needed + optional if c in df.columns]
    df = df[available].copy()

    # STEP 1 — duplicates
    before = len(df)
    df = df.drop_duplicates()
    print(f"[Step 1] Removed {before - len(df)} duplicates")

    # STEP 2 — missing values  (pandas 2.0 safe — NO inplace)
    for col in df.select_dtypes(include='number').columns:
        df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].fillna(df[col].mode()[0])
    print(f"[Step 2] Missing values filled (remaining: {df.isnull().sum().sum()})")

    # STEP 3 — remove zero rows
    before = len(df)
    df = df[(df['area'] > 0) & (df['production'] > 0)]
    print(f"[Step 3] Removed {before - len(df)} zero-area/production rows")

    # STEP 4 — create yield target
    df['Yield'] = df['production'] / df['area']
    print(f"[Step 4] Yield stats: mean={df['Yield'].mean():.2f} "
          f"min={df['Yield'].min():.2f} max={df['Yield'].max():.2f}")

    # STEP 5 — cap yield outliers
    Q1, Q3 = df['Yield'].quantile(0.25), df['Yield'].quantile(0.75)
    IQR = Q3 - Q1
    before = len(df)
    df = df[(df['Yield'] >= Q1 - 1.5*IQR) & (df['Yield'] <= Q3 + 1.5*IQR)]
    print(f"[Step 5] Removed {before - len(df)} yield outliers")

    # STEP 6 — log-transform target
    y = np.log1p(df['Yield'].values)
    print(f"[Step 6] Log-transformed target range: {y.min():.2f} to {y.max():.2f}")

    # STEP 7 — encode categoricals
    crop_enc   = LabelEncoder()
    season_enc = LabelEncoder()
    state_enc  = LabelEncoder()
    df['crop_enc']   = crop_enc.fit_transform(df['crop'].astype(str))
    df['season_enc'] = season_enc.fit_transform(df['season'].astype(str))
    df['state_enc']  = state_enc.fit_transform(df['state'].astype(str))
    joblib.dump(crop_enc,   CROP_ENC_PATH)
    joblib.dump(season_enc, SEASON_ENC_PATH)
    joblib.dump(state_enc,  STATE_ENC_PATH)
    print(f"[Step 7] Crops:{len(crop_enc.classes_)}  "
          f"Seasons:{list(season_enc.classes_)}  "
          f"States:{len(state_enc.classes_)}")

    # STEP 8 — build feature matrix (dynamic — includes optional cols if present)
    FEATURE_COLS = ['crop_enc', 'season_enc', 'state_enc', 'area']
    for opt in ['rainfall', 'fertilizer', 'pesticide']:
        if opt in df.columns:
            FEATURE_COLS.append(opt)

    X = df[FEATURE_COLS].values
    print(f"[Step 8] Feature matrix: {X.shape}  cols={FEATURE_COLS}")

    # Save optional column defaults (mean values) for Streamlit UI
    opt_defaults = {}
    for opt in ['rainfall', 'fertilizer', 'pesticide']:
        if opt in df.columns:
            opt_defaults[opt] = float(df[opt].mean())
    joblib.dump(opt_defaults, OPT_DEFAULTS)

    # STEP 9 — train/test split
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # STEP 10 — scale (fit on train only)
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test  = scaler.transform(X_test_raw)
    joblib.dump(scaler, SCALER_PATH)

    # ── CRITICAL: Save exact feature list so yield_page sends correct shape ───
    joblib.dump(FEATURE_COLS, FEAT_COLS_PATH)

    print(f"\n[Step 9-10] Train:{X_train.shape[0]}  Test:{X_test.shape[0]}")
    print(f"  Feature cols saved → {FEAT_COLS_PATH}")
    print(f"  Optional defaults  → {opt_defaults}")
    print(f"\nPreprocessing complete.")

    return X_train, X_test, y_train, y_test, FEATURE_COLS, crop_enc, season_enc, state_enc


if __name__ == '__main__':
    preprocess()