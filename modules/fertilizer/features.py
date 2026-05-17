"""
Module 2 — Fertilizer Recommendation
Step 4: Feature Engineering

New feature created:
  Nutrient_Balance_Index (NBI) = (N × 0.5) + (P × 0.3) + (K × 0.2)

Why NBI?
  - Weights nitrogen highest (most important macro-nutrient)
  - A single number summarizing overall soil nutrient health
  - Helps differentiate fertilizers for nutrient-deficient vs healthy soils

Also computes:
  NP_deficit  = target N - current N  (how much N is missing)
  PK_ratio    = Phosphorous / (Potassium + epsilon)

How to run:
  python modules/fertilizer/features.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import os

NUMERIC_COLS  = ['Temparature', 'Humidity', 'Moisture',
                 'Nitrogen', 'Potassium', 'Phosphorous']
OUTPUT_DIR    = 'notebooks/eda_plots'
os.makedirs(OUTPUT_DIR, exist_ok=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds 3 derived features to the fertilizer dataframe.
    Call BEFORE encoding and scaling.

    Args:
        df: Raw dataframe with N, P, K columns

    Returns:
        df: Dataframe with 3 new feature columns
    """
    df = df.copy()
    df.columns = df.columns.str.strip()

    # ── Feature 1: Nutrient Balance Index ────────────────────────────────────
    # Weighted combination reflecting agronomic importance of each macro-nutrient
    # N = 0.5 weight (most critical for plant growth)
    # P = 0.3 weight (root development, flowering)
    # K = 0.2 weight (disease resistance, water regulation)
    df['Nutrient_Balance_Index'] = (
        df['Nitrogen']    * 0.5 +
        df['Phosphorous'] * 0.3 +
        df['Potassium']   * 0.2
    )

    # ── Feature 2: N to P ratio ───────────────────────────────────────────────
    # High ratio → Nitrogen-heavy soil → needs phosphorous-heavy fertilizer
    df['NP_ratio'] = df['Nitrogen'] / (df['Phosphorous'] + 1e-6)

    # ── Feature 3: P to K ratio ───────────────────────────────────────────────
    # Helps identify soils needing potassium-heavy fertilizers
    df['PK_ratio'] = df['Phosphorous'] / (df['Potassium'] + 1e-6)

    print("Feature engineering complete.")
    print(f"  NBI range     : {df['Nutrient_Balance_Index'].min():.2f}"
          f" – {df['Nutrient_Balance_Index'].max():.2f}")
    print(f"  NP_ratio range: {df['NP_ratio'].min():.2f}"
          f" – {df['NP_ratio'].max():.2f}")
    print(f"  PK_ratio range: {df['PK_ratio'].min():.2f}"
          f" – {df['PK_ratio'].max():.2f}")

    return df


def plot_nbi_by_fertilizer(df: pd.DataFrame):
    """
    Visualizes how NBI varies across fertilizer classes.
    High NBI → nutrient-rich soil → less fertilizer needed.
    """
    df = engineer_features(df)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Nutrient Balance Index (NBI) Analysis', fontsize=13)

    # NBI by fertilizer class
    sns_data = [(fert, nbi)
                for fert, nbi in zip(df['Fertilizer Name'],
                                     df['Nutrient_Balance_Index'])]
    fert_groups = {}
    for fert, nbi in sns_data:
        fert_groups.setdefault(fert, []).append(nbi)

    # Box plot per fertilizer
    labels = list(fert_groups.keys())
    values = [fert_groups[l] for l in labels]
    axes[0].boxplot(values, labels=labels, patch_artist=True,
                    boxprops=dict(facecolor='#C0DD97', color='#3B6D11'),
                    medianprops=dict(color='#27500A', linewidth=2))
    axes[0].set_title('NBI Distribution by Fertilizer')
    axes[0].set_xlabel('Fertilizer Type')
    axes[0].set_ylabel('NBI Value')
    axes[0].tick_params(axis='x', rotation=30, labelsize=8)

    # NBI histogram overall
    axes[1].hist(df['Nutrient_Balance_Index'], bins=25,
                 color='#3B6D11', edgecolor='white', alpha=0.85)
    axes[1].axvline(df['Nutrient_Balance_Index'].mean(),
                    color='red', linestyle='--',
                    label=f"Mean: {df['Nutrient_Balance_Index'].mean():.1f}")
    axes[1].set_title('Overall NBI Distribution')
    axes[1].set_xlabel('Nutrient Balance Index')
    axes[1].set_ylabel('Frequency')
    axes[1].legend()

    plt.tight_layout()
    path = f'{OUTPUT_DIR}/07_fert_nbi.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"✓ Saved: {path}")


def compare_feature_importance(df: pd.DataFrame):
    """
    Trains Quick RF to rank feature importance before vs after engineering.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    df = df.copy()
    df.columns = df.columns.str.strip()

    le_soil  = LabelEncoder()
    le_crop  = LabelEncoder()
    le_label = LabelEncoder()

    df['Soil Type Encoded'] = le_soil.fit_transform(df['Soil Type'])
    df['Crop Type Encoded'] = le_crop.fit_transform(df['Crop Type'])
    y = le_label.fit_transform(df['Fertilizer Name'])

    base_cols = NUMERIC_COLS + ['Soil Type Encoded', 'Crop Type Encoded']
    eng_df    = engineer_features(df)
    eng_cols  = base_cols + ['Nutrient_Balance_Index', 'NP_ratio', 'PK_ratio']

    rf_base = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_base.fit(df[base_cols], y)

    rf_eng  = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_eng.fit(eng_df[eng_cols], y)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Feature Importance: Before vs After Engineering', fontsize=13)

    imp_base = pd.Series(rf_base.feature_importances_,
                         index=base_cols).sort_values(ascending=True)
    axes[0].barh(imp_base.index, imp_base.values, color='#97C459')
    axes[0].set_title('Original 8 Features')
    axes[0].set_xlabel('Importance Score')

    imp_eng  = pd.Series(rf_eng.feature_importances_,
                         index=eng_cols).sort_values(ascending=True)
    colors   = ['#3B6D11' if c in ['Nutrient_Balance_Index', 'NP_ratio', 'PK_ratio']
                else '#97C459' for c in imp_eng.index]
    axes[1].barh(imp_eng.index, imp_eng.values, color=colors)
    axes[1].set_title('With Engineered Features (dark = new)')
    axes[1].set_xlabel('Importance Score')

    plt.tight_layout()
    path = f'{OUTPUT_DIR}/08_fert_importance.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {path}")

    print(f"\nTop feature (original)   : {imp_base.idxmax()}")
    print(f"Top feature (engineered) : {imp_eng.idxmax()}")


if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    df = pd.read_csv('data/fertilizer_prediction.csv')
    plot_nbi_by_fertilizer(df)
    compare_feature_importance(df)