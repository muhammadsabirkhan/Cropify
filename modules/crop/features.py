"""
Module 1 — Crop Recommendation
Step 4: Feature Engineering

New features created:
  NP_ratio  = N / (P + epsilon)   → Nitrogen-to-Phosphorus ratio
  NK_ratio  = N / (K + epsilon)   → Nitrogen-to-Potassium ratio

Why these features:
  - Crops needing high nitrogen (cereals) vs high potassium (fruits) differ
  - The ratio captures relative nutrient balance, not just absolute amounts
  - Feature importance analysis validates these additions

How to run:
  python modules/crop/features.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import os

FEATURE_COLS = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
OUTPUT_DIR   = 'notebooks/eda_plots'
os.makedirs(OUTPUT_DIR, exist_ok=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds 2 derived ratio features to the dataframe.
    Call this BEFORE scaling and splitting.

    Args:
        df: Raw dataframe with N, P, K columns

    Returns:
        df: Dataframe with 2 additional columns
    """

    # Epsilon (1e-6) prevents division-by-zero for P=0 or K=0 rows
    df = df.copy()

    # Feature 1: N/P ratio
    # High value → nitrogen-rich soil → good for leafy crops like spinach
    df['NP_ratio'] = df['N'] / (df['P'] + 1e-6)

    # Feature 2: N/K ratio
    # Low value → potassium-rich relative to nitrogen → good for fruits
    df['NK_ratio'] = df['N'] / (df['K'] + 1e-6)

    print("Feature engineering complete.")
    print(f"  Added: NP_ratio (range: {df['NP_ratio'].min():.2f} – {df['NP_ratio'].max():.2f})")
    print(f"  Added: NK_ratio (range: {df['NK_ratio'].min():.2f} – {df['NK_ratio'].max():.2f})")

    return df


def compare_importance_with_without(df: pd.DataFrame):
    """
    Trains two Random Forest models:
      - Without engineered features (7 features)
      - With engineered features (9 features)
    Compares feature importance to justify the additions.
    """

    le = LabelEncoder()
    y  = le.fit_transform(df['label'])

    # Without new features
    X_base = df[FEATURE_COLS]
    rf_base = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_base.fit(X_base, y)

    # With new features
    df_eng = engineer_features(df)
    extended_cols = FEATURE_COLS + ['NP_ratio', 'NK_ratio']
    X_eng = df_eng[extended_cols]
    rf_eng = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_eng.fit(X_eng, y)

    # Plot comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Feature Importance: Before vs After Engineering', fontsize=13)

    # Left: original features
    imp_base = pd.Series(rf_base.feature_importances_,
                         index=FEATURE_COLS).sort_values(ascending=True)
    axes[0].barh(imp_base.index, imp_base.values, color='#97C459')
    axes[0].set_title('Original 7 Features')
    axes[0].set_xlabel('Importance Score')

    # Right: engineered features
    imp_eng = pd.Series(rf_eng.feature_importances_,
                        index=extended_cols).sort_values(ascending=True)
    colors = ['#3B6D11' if col in ['NP_ratio', 'NK_ratio'] else '#97C459'
              for col in imp_eng.index]
    axes[1].barh(imp_eng.index, imp_eng.values, color=colors)
    axes[1].set_title('With Engineered Features (green = new)')
    axes[1].set_xlabel('Importance Score')

    plt.tight_layout()
    path = f'{OUTPUT_DIR}/07_feature_eng_comparison.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"\n✓ Saved: {path}")

    print(f"\nTop feature (original):    {imp_base.idxmax()}")
    print(f"Top feature (engineered):  {imp_eng.idxmax()}")


if __name__ == '__main__':
    df = pd.read_csv('data/crop_recommendation.csv')
    compare_importance_with_without(df)