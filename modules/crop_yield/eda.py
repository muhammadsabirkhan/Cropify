"""
Module 3 — Crop Yield Prediction
Step 3: Exploratory Data Analysis (EDA)

Generates 6 plots saved to notebooks/eda_plots/:
  01_yield_hist.png        — Yield distribution (raw + log)
  02_yield_by_crop.png     — Top 10 crops by avg yield (bar)
  03_yield_by_season.png   — Yield distribution by season (boxplot)
  04_yield_by_state.png    — Top 10 states by avg yield (bar)
  05_yield_heatmap.png     — Correlation matrix of numeric features
  06_yield_scatter.png     — Area vs Yield scatter plot

Run with:
  python -m modules.yield.eda
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from modules.crop_yield.preprocessing import _detect_columns

CSV_PATH   = 'data/crop_yield.csv'
OUTPUT_DIR = 'notebooks/eda_plots'
os.makedirs(OUTPUT_DIR, exist_ok=True)
GREEN = '#3B6D11'


def run_eda(csv_path: str = CSV_PATH):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    col_map  = _detect_columns(df)
    rename   = {v: k for k, v in col_map.items() if v != k}
    if rename:
        df = df.rename(columns=rename)

    # Create Yield column
    df = df[(df['area'] > 0) & (df['production'] > 0)]
    df['Yield'] = df['production'] / df['area']

    # Cap extreme outliers for better plots
    q99 = df['Yield'].quantile(0.99)
    df  = df[df['Yield'] <= q99]

    print(f"Running EDA on {len(df)} rows after cleaning...")

    # ─────────────────────────────────────────────────────────────────────────
    # PLOT 1: Yield distribution — raw vs log-transformed
    # ─────────────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle('Crop Yield Distribution', fontsize=13)

    axes[0].hist(df['Yield'], bins=50, color=GREEN,
                 edgecolor='white', alpha=0.85)
    axes[0].set_title('Raw Yield (skewed right)')
    axes[0].set_xlabel('Yield (kg/ha)')
    axes[0].set_ylabel('Frequency')

    axes[1].hist(np.log1p(df['Yield']), bins=50, color='#0F6E56',
                 edgecolor='white', alpha=0.85)
    axes[1].set_title('Log-Transformed Yield (normal)')
    axes[1].set_xlabel('log(1 + Yield)')
    axes[1].set_ylabel('Frequency')

    plt.tight_layout()
    p = f'{OUTPUT_DIR}/01_yield_hist.png'
    plt.savefig(p, dpi=150, bbox_inches='tight'); plt.show()
    print(f"✓ {p}")

    # ─────────────────────────────────────────────────────────────────────────
    # PLOT 2: Top 10 crops by average yield
    # ─────────────────────────────────────────────────────────────────────────
    top_crops = (df.groupby('crop')['Yield']
                   .mean()
                   .sort_values(ascending=False)
                   .head(10))

    plt.figure(figsize=(12, 5))
    bars = plt.bar(top_crops.index, top_crops.values,
                   color=GREEN, edgecolor='white', alpha=0.88)
    for bar, val in zip(bars, top_crops.values):
        plt.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 10,
                 f'{val:.0f}', ha='center', va='bottom', fontsize=8)
    plt.title('Top 10 Crops by Average Yield (kg/ha)', fontsize=12)
    plt.xlabel('Crop')
    plt.ylabel('Average Yield (kg/ha)')
    plt.xticks(rotation=35, ha='right')
    plt.tight_layout()
    p = f'{OUTPUT_DIR}/02_yield_by_crop.png'
    plt.savefig(p, dpi=150, bbox_inches='tight'); plt.show()
    print(f"✓ {p}")

    # ─────────────────────────────────────────────────────────────────────────
    # PLOT 3: Yield by Season (boxplot)
    # ─────────────────────────────────────────────────────────────────────────
    if 'season' in df.columns:
        plt.figure(figsize=(11, 6))
        order = df.groupby('season')['Yield'].median().sort_values(ascending=False).index
        sns.boxplot(data=df, x='season', y='Yield',
                    order=order, palette='Set2', linewidth=0.8)
        plt.title('Yield Distribution by Crop Season', fontsize=12)
        plt.xlabel('Season')
        plt.ylabel('Yield (kg/ha)')
        plt.xticks(rotation=20)
        plt.tight_layout()
        p = f'{OUTPUT_DIR}/03_yield_by_season.png'
        plt.savefig(p, dpi=150, bbox_inches='tight'); plt.show()
        print(f"✓ {p}")

    # ─────────────────────────────────────────────────────────────────────────
    # PLOT 4: Top 10 states by average yield
    # ─────────────────────────────────────────────────────────────────────────
    if 'state' in df.columns:
        top_states = (df.groupby('state')['Yield']
                        .mean()
                        .sort_values(ascending=False)
                        .head(10))
        plt.figure(figsize=(12, 5))
        plt.bar(top_states.index, top_states.values,
                color='#854F0B', edgecolor='white', alpha=0.88)
        plt.title('Top 10 States by Average Crop Yield', fontsize=12)
        plt.xlabel('State')
        plt.ylabel('Average Yield (kg/ha)')
        plt.xticks(rotation=35, ha='right')
        plt.tight_layout()
        p = f'{OUTPUT_DIR}/04_yield_by_state.png'
        plt.savefig(p, dpi=150, bbox_inches='tight'); plt.show()
        print(f"✓ {p}")

    # ─────────────────────────────────────────────────────────────────────────
    # PLOT 5: Correlation heatmap (numeric features)
    # ─────────────────────────────────────────────────────────────────────────
    num_df = df.select_dtypes(include='number')
    if 'Yield' not in num_df.columns:
        num_df['Yield'] = df['Yield']

    plt.figure(figsize=(9, 7))
    sns.heatmap(num_df.corr(), annot=True, fmt='.2f',
                cmap='YlGn', linewidths=0.5, square=True,
                vmin=-1, vmax=1,
                cbar_kws={'shrink': 0.8, 'label': 'Pearson r'})
    plt.title('Correlation Matrix — Yield Features', pad=12)
    plt.tight_layout()
    p = f'{OUTPUT_DIR}/05_yield_heatmap.png'
    plt.savefig(p, dpi=150, bbox_inches='tight'); plt.show()
    print(f"✓ {p}")

    # ─────────────────────────────────────────────────────────────────────────
    # PLOT 6: Area vs Yield scatter
    # ─────────────────────────────────────────────────────────────────────────
    plt.figure(figsize=(10, 6))
    plt.scatter(np.log1p(df['area']), np.log1p(df['Yield']),
                alpha=0.3, s=10, color=GREEN)
    plt.xlabel('log(1 + Area) [hectares]', fontsize=11)
    plt.ylabel('log(1 + Yield) [kg/ha]',   fontsize=11)
    plt.title('Area vs Yield (log scale)', fontsize=12)
    plt.tight_layout()
    p = f'{OUTPUT_DIR}/06_yield_scatter.png'
    plt.savefig(p, dpi=150, bbox_inches='tight'); plt.show()
    print(f"✓ {p}")

    print(f"\n✓ All 6 Module 3 EDA plots saved to {OUTPUT_DIR}/")

    # ── Key stats for report ──────────────────────────────────────────────────
    print("\n── Key Insights ─────────────────────────────────────")
    print(f"  Highest yield crop : {top_crops.idxmax()} "
          f"({top_crops.max():.0f} kg/ha)")
    print(f"  Dataset yield range: {df['Yield'].min():.1f} "
          f"– {df['Yield'].max():.1f} kg/ha")
    print(f"  Mean yield         : {df['Yield'].mean():.1f} kg/ha")


if __name__ == '__main__':
    run_eda()