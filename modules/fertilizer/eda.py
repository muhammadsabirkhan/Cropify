"""
Module 2 — Fertilizer Recommendation
Step 3: Exploratory Data Analysis (EDA)

Generates 6 plots:
  01_fert_histograms.png     — Numeric feature distributions
  02_fert_boxplots.png       — Nutrient levels by fertilizer class
  03_fert_heatmap.png        — Correlation matrix
  04_fert_scatter.png        — N vs P scatter by fertilizer
  05_fert_class_dist.png     — Fertilizer class frequency
  06_fert_soil_crop.png      — Soil type & crop type counts

How to run:
  python modules/fertilizer/eda.py
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

CSV_PATH   = 'data/fertilizer_prediction.csv'
OUTPUT_DIR = 'notebooks/eda_plots'
os.makedirs(OUTPUT_DIR, exist_ok=True)

NUMERIC_COLS = ['Temparature', 'Humidity', 'Moisture',
                'Nitrogen', 'Potassium', 'Phosphorous']
GREEN  = '#3B6D11'
TEAL   = '#0F6E56'
AMBER  = '#854F0B'


def run_eda(csv_path: str = CSV_PATH):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    print(f"Running EDA on fertilizer dataset: {df.shape}")

    # ─────────────────────────────────────────────────────────────────────────
    # PLOT 1: Histograms — numeric feature distributions
    # ─────────────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle('Fertilizer Dataset — Feature Distributions', fontsize=13)
    axes = axes.flatten()

    colors = [GREEN, TEAL, AMBER, '#97C459', '#1D9E75', '#EF9F27']
    for i, col in enumerate(NUMERIC_COLS):
        axes[i].hist(df[col], bins=25, color=colors[i],
                     edgecolor='white', alpha=0.85)
        axes[i].axvline(df[col].mean(), color='red', linestyle='--',
                        linewidth=1.2, label=f'μ={df[col].mean():.1f}')
        axes[i].set_title(col, fontsize=11)
        axes[i].set_xlabel('Value')
        axes[i].set_ylabel('Frequency')
        axes[i].legend(fontsize=8)

    plt.tight_layout()
    p1 = f'{OUTPUT_DIR}/01_fert_histograms.png'
    plt.savefig(p1, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"✓ Saved: {p1}")

    # ─────────────────────────────────────────────────────────────────────────
    # PLOT 2: Boxplots — N, P, K by fertilizer class
    # Shows which fertilizer types need high/low nutrient levels
    # ─────────────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    fig.suptitle('Nutrient Levels by Fertilizer Type', fontsize=13)

    for i, col in enumerate(['Nitrogen', 'Phosphorous', 'Potassium']):
        sns.boxplot(data=df, x='Fertilizer Name', y=col,
                    ax=axes[i], palette='Set2', linewidth=0.8)
        axes[i].set_title(f'{col} by Fertilizer', fontsize=11)
        axes[i].set_xlabel('')
        axes[i].tick_params(axis='x', rotation=35, labelsize=8)

    plt.tight_layout()
    p2 = f'{OUTPUT_DIR}/02_fert_boxplots.png'
    plt.savefig(p2, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"✓ Saved: {p2}")

    # ─────────────────────────────────────────────────────────────────────────
    # PLOT 3: Correlation Heatmap (numeric features only)
    # ─────────────────────────────────────────────────────────────────────────
    plt.figure(figsize=(9, 7))
    corr = df[NUMERIC_COLS].corr()
    sns.heatmap(corr, annot=True, fmt='.2f',
                cmap='coolwarm', linewidths=0.5,
                vmin=-1, vmax=1, square=True,
                cbar_kws={'shrink': 0.8, 'label': 'Pearson r'})
    plt.title('Pearson Correlation — Fertilizer Features', pad=12)
    plt.tight_layout()
    p3 = f'{OUTPUT_DIR}/03_fert_heatmap.png'
    plt.savefig(p3, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"✓ Saved: {p3}")

    # ─────────────────────────────────────────────────────────────────────────
    # PLOT 4: Scatter — Nitrogen vs Phosphorous colored by fertilizer
    # ─────────────────────────────────────────────────────────────────────────
    plt.figure(figsize=(11, 7))
    fertilizers = df['Fertilizer Name'].unique()
    colors_sc   = plt.cm.tab10.colors

    for i, fert in enumerate(fertilizers):
        sub = df[df['Fertilizer Name'] == fert]
        plt.scatter(sub['Nitrogen'], sub['Phosphorous'],
                    label=fert, alpha=0.55, s=22,
                    color=colors_sc[i % len(colors_sc)])

    plt.xlabel('Nitrogen', fontsize=11)
    plt.ylabel('Phosphorous', fontsize=11)
    plt.title('Nitrogen vs Phosphorous by Fertilizer Type', fontsize=12)
    plt.legend(title='Fertilizer', bbox_to_anchor=(1.02, 1),
               loc='upper left', fontsize=8)
    plt.tight_layout()
    p4 = f'{OUTPUT_DIR}/04_fert_scatter.png'
    plt.savefig(p4, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"✓ Saved: {p4}")

    # ─────────────────────────────────────────────────────────────────────────
    # PLOT 5: Class Distribution Bar
    # ─────────────────────────────────────────────────────────────────────────
    plt.figure(figsize=(11, 5))
    counts = df['Fertilizer Name'].value_counts()
    bars   = plt.bar(counts.index, counts.values,
                     color=GREEN, edgecolor='white', alpha=0.88)

    for bar, val in zip(bars, counts.values):
        plt.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 2, str(val),
                 ha='center', va='bottom', fontsize=9)

    plt.title('Fertilizer Class Distribution', fontsize=12)
    plt.xlabel('Fertilizer')
    plt.ylabel('Count')
    plt.xticks(rotation=30, ha='right', fontsize=9)
    plt.tight_layout()
    p5 = f'{OUTPUT_DIR}/05_fert_class_dist.png'
    plt.savefig(p5, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"✓ Saved: {p5}")

    # ─────────────────────────────────────────────────────────────────────────
    # PLOT 6: Categorical features — Soil Type & Crop Type counts
    # ─────────────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Categorical Feature Distributions', fontsize=13)

    soil_counts = df['Soil Type'].value_counts()
    axes[0].bar(soil_counts.index, soil_counts.values,
                color=TEAL, edgecolor='white', alpha=0.88)
    axes[0].set_title('Soil Type Distribution')
    axes[0].set_xlabel('Soil Type')
    axes[0].set_ylabel('Count')
    axes[0].tick_params(axis='x', rotation=20)

    crop_counts = df['Crop Type'].value_counts()
    axes[1].bar(crop_counts.index, crop_counts.values,
                color=AMBER, edgecolor='white', alpha=0.88)
    axes[1].set_title('Crop Type Distribution')
    axes[1].set_xlabel('Crop Type')
    axes[1].set_ylabel('Count')
    axes[1].tick_params(axis='x', rotation=30, labelsize=8)

    plt.tight_layout()
    p6 = f'{OUTPUT_DIR}/06_fert_soil_crop.png'
    plt.savefig(p6, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"✓ Saved: {p6}")

    print(f"\n✓ All 6 Module 2 EDA plots saved to: {OUTPUT_DIR}/")

    # ── Print key stats for report ────────────────────────────────────────────
    print("\n── Key EDA Insights ────────────────────────────────")
    print(f"  Most needed fertilizer : {df['Fertilizer Name'].mode()[0]}")
    print(f"  Most common soil type  : {df['Soil Type'].mode()[0]}")
    print(f"  Most common crop type  : {df['Crop Type'].mode()[0]}")
    print(f"  Avg Nitrogen level     : {df['Nitrogen'].mean():.1f}")
    print(f"  Avg Phosphorous level  : {df['Phosphorous'].mean():.1f}")
    print(f"  Avg Potassium level    : {df['Potassium'].mean():.1f}")


if __name__ == '__main__':
    run_eda()