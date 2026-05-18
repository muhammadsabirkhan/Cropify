"""
Module 3 — Crop Yield Prediction
Step 4: Feature Engineering

New features:
  Area_log          = log1p(area)         — reduces area skewness
  Area_Yield_ratio  = area / mean_yield   — relative productivity signal

Also plots feature importance using Random Forest Regressor.

Run with:
  python -m modules.yield.features
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from modules.crop_yield.preprocessing import _detect_columns

CSV_PATH   = 'data/crop_yield.csv'
OUTPUT_DIR = 'notebooks/eda_plots'
os.makedirs(OUTPUT_DIR, exist_ok=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds 2 engineered features.
    Call BEFORE scaling and splitting.
    """
    df = df.copy()

    # Feature 1: log(1 + area) — makes area more normally distributed
    df['Area_log'] = np.log1p(df['area'])

    # Feature 2: Area divided by overall mean yield
    # Normalizes area relative to average productivity
    mean_yield = df['Yield'].mean() if 'Yield' in df.columns else 1.0
    df['Area_Yield_ratio'] = df['area'] / (mean_yield + 1e-6)

    print("Feature engineering complete.")
    print(f"  Area_log range        : {df['Area_log'].min():.2f} "
          f"– {df['Area_log'].max():.2f}")
    print(f"  Area_Yield_ratio range: {df['Area_Yield_ratio'].min():.4f} "
          f"– {df['Area_Yield_ratio'].max():.4f}")

    return df


def plot_feature_importance(df: pd.DataFrame):
    """Trains a quick RF Regressor and shows feature importance."""

    le_crop   = LabelEncoder()
    le_season = LabelEncoder()
    le_state  = LabelEncoder()

    df['crop_enc']   = le_crop.fit_transform(df['crop'].astype(str))
    df['season_enc'] = le_season.fit_transform(df['season'].astype(str))
    df['state_enc']  = le_state.fit_transform(df['state'].astype(str))

    feature_cols = ['crop_enc', 'season_enc', 'state_enc', 'area', 'Area_log']
    for opt in ['rainfall', 'fertilizer', 'pesticide']:
        if opt in df.columns:
            feature_cols.append(opt)

    X = df[feature_cols]
    y = np.log1p(df['Yield'])

    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X, y)

    imp = pd.Series(rf.feature_importances_,
                    index=feature_cols).sort_values(ascending=True)

    plt.figure(figsize=(9, 6))
    colors = ['#3B6D11' if v == imp.max() else '#97C459' for v in imp.values]
    bars = plt.barh(imp.index, imp.values, color=colors)
    for bar, val in zip(bars, imp.values):
        plt.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
                 f'{val:.3f}', va='center', fontsize=9)
    plt.title('Feature Importance — RF Regressor (Module 3)', fontsize=12)
    plt.xlabel('Importance Score')
    plt.tight_layout()
    path = f'{OUTPUT_DIR}/07_yield_importance.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"✓ Saved: {path}")
    print(f"  Top feature: {imp.idxmax()}")


if __name__ == '__main__':
    df = pd.read_csv(CSV_PATH)
    df.columns = df.columns.str.strip()
    col_map = _detect_columns(df)
    rename  = {v: k for k, v in col_map.items() if v != k}
    if rename:
        df = df.rename(columns=rename)
    df = df[(df['area'] > 0) & (df['production'] > 0)].copy()
    df['Yield'] = df['production'] / df['area']
    q99 = df['Yield'].quantile(0.99)
    df  = df[df['Yield'] <= q99]
    df  = engineer_features(df)
    plot_feature_importance(df)