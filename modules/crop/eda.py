"""
Module 1 — Crop Recommendation
Step 3: Exploratory Data Analysis (EDA)

Generates 6 plots and saves them as PNG files for the report:
  01_histograms.png     — Distribution of each feature
  02_boxplots.png       — Feature spread by crop class
  03_heatmap.png        — Pearson correlation matrix
  04_scatter.png        — Temperature vs Humidity by crop
  05_class_dist.png     — Label frequency bar chart
  06_importance.png     — Feature importance (Random Forest)

How to run:
  python modules/crop/eda.py

Output saved to: notebooks/eda_plots/
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder


# ── Config ────────────────────────────────────────────────────────────────────
CSV_PATH    = 'data/crop_recommendation.csv'
OUTPUT_DIR  = 'notebooks/eda_plots'
FEATURE_COLS = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
GREEN = '#3B6D11'

os.makedirs(OUTPUT_DIR, exist_ok=True)


def run_eda(csv_path: str = CSV_PATH):
    df = pd.read_csv(csv_path)
    print(f"Running EDA on {len(df)} rows...\n")

    # ─────────────────────────────────────────────────────────────────────────
    # PLOT 1: Histograms — distribution of each numeric feature
    # Purpose: See if data is skewed, normally distributed, or bimodal
    # ─────────────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle('Feature Distributions — Crop Dataset', fontsize=14, y=1.01)
    axes = axes.flatten()

    for i, col in enumerate(FEATURE_COLS):
        axes[i].hist(df[col], bins=30, color=GREEN,
                     edgecolor='white', alpha=0.85)
        axes[i].set_title(f'{col}', fontsize=11)
        axes[i].set_xlabel('Value')
        axes[i].set_ylabel('Frequency')

        # Annotate mean line
        mean_val = df[col].mean()
        axes[i].axvline(mean_val, color='#D85A30', linestyle='--',
                        linewidth=1.2, label=f'Mean: {mean_val:.1f}')
        axes[i].legend(fontsize=8)

    axes[-1].axis('off')
    plt.tight_layout()
    path1 = f'{OUTPUT_DIR}/01_histograms.png'
    plt.savefig(path1, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"✓ Saved: {path1}")

    # ─────────────────────────────────────────────────────────────────────────
    # PLOT 2: Boxplots — feature spread across top 6 crops
    # Purpose: See median, IQR, and outliers for each crop class
    # ─────────────────────────────────────────────────────────────────────────
    top6 = df['label'].value_counts().head(6).index.tolist()
    df6  = df[df['label'].isin(top6)]

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle('Feature Distribution by Crop (Top 6 Classes)', fontsize=13)
    axes = axes.flatten()

    for i, col in enumerate(['N', 'P', 'K', 'temperature', 'humidity', 'ph']):
        sns.boxplot(data=df6, x='label', y=col, ax=axes[i],
                    palette='Set2', linewidth=0.8)
        axes[i].set_title(f'{col} by Crop', fontsize=11)
        axes[i].set_xlabel('')
        axes[i].tick_params(axis='x', rotation=30, labelsize=9)

    plt.tight_layout()
    path2 = f'{OUTPUT_DIR}/02_boxplots.png'
    plt.savefig(path2, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"✓ Saved: {path2}")

    # ─────────────────────────────────────────────────────────────────────────
    # PLOT 3: Correlation Heatmap
    # Purpose: Identify multicollinearity between features
    # Values close to +1 or -1 mean strong linear relationship
    # ─────────────────────────────────────────────────────────────────────────
    plt.figure(figsize=(9, 7))
    corr = df[FEATURE_COLS].corr()

    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)  # Upper triangle

    sns.heatmap(
        corr,
        annot=True,
        fmt='.2f',
        cmap='YlGn',
        linewidths=0.6,
        square=True,
        vmin=-1, vmax=1,
        cbar_kws={'shrink': 0.75, 'label': 'Pearson r'}
    )
    plt.title('Pearson Correlation Matrix — Crop Features', pad=14)
    plt.tight_layout()
    path3 = f'{OUTPUT_DIR}/03_heatmap.png'
    plt.savefig(path3, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"✓ Saved: {path3}")

    # ─────────────────────────────────────────────────────────────────────────
    # PLOT 4: Scatter Plot — Temperature vs Humidity (colored by crop)
    # Purpose: See if crops cluster in feature space
    # ─────────────────────────────────────────────────────────────────────────
    plt.figure(figsize=(12, 7))

    top8 = df['label'].value_counts().head(8).index.tolist()
    df8  = df[df['label'].isin(top8)]
    colors = plt.cm.tab10.colors

    for i, crop in enumerate(top8):
        sub = df8[df8['label'] == crop]
        plt.scatter(sub['temperature'], sub['humidity'],
                    label=crop, alpha=0.55, s=20,
                    color=colors[i % len(colors)])

    plt.xlabel('Temperature (°C)', fontsize=11)
    plt.ylabel('Humidity (%)',      fontsize=11)
    plt.title('Temperature vs Humidity by Crop Type', fontsize=12)
    plt.legend(title='Crop', bbox_to_anchor=(1.02, 1),
               loc='upper left', fontsize=9)
    plt.tight_layout()
    path4 = f'{OUTPUT_DIR}/04_scatter.png'
    plt.savefig(path4, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"✓ Saved: {path4}")

    # ─────────────────────────────────────────────────────────────────────────
    # PLOT 5: Class Distribution Bar Chart
    # Purpose: Check if dataset is balanced (equal samples per crop)
    # ─────────────────────────────────────────────────────────────────────────
    plt.figure(figsize=(14, 5))
    counts = df['label'].value_counts().sort_values(ascending=False)
    bars = plt.bar(counts.index, counts.values,
                   color=GREEN, edgecolor='white', alpha=0.88)

    # Add count labels on top of each bar
    for bar, count in zip(bars, counts.values):
        plt.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 2,
                 str(count),
                 ha='center', va='bottom', fontsize=8)

    plt.title('Samples per Crop Class', fontsize=12)
    plt.xlabel('Crop')
    plt.ylabel('Number of Records')
    plt.xticks(rotation=45, ha='right', fontsize=9)
    plt.tight_layout()
    path5 = f'{OUTPUT_DIR}/05_class_dist.png'
    plt.savefig(path5, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"✓ Saved: {path5}")

    # ─────────────────────────────────────────────────────────────────────────
    # PLOT 6: Feature Importance (quick Random Forest fit)
    # Purpose: Which features matter most for predicting crop?
    # ─────────────────────────────────────────────────────────────────────────
    le  = LabelEncoder()
    y   = le.fit_transform(df['label'])
    rf  = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(df[FEATURE_COLS], y)

    importances = pd.Series(rf.feature_importances_, index=FEATURE_COLS)
    importances = importances.sort_values(ascending=True)

    colors_bar = [GREEN if v == importances.max() else '#97C459'
                  for v in importances.values]

    plt.figure(figsize=(8, 6))
    bars = plt.barh(importances.index, importances.values,
                    color=colors_bar, edgecolor='white')
    plt.xlabel('Importance Score')
    plt.title('Feature Importance — Random Forest', fontsize=12)

    for bar, val in zip(bars, importances.values):
        plt.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
                 f'{val:.3f}', va='center', fontsize=9)

    plt.tight_layout()
    path6 = f'{OUTPUT_DIR}/06_importance.png'
    plt.savefig(path6, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"✓ Saved: {path6}")

    print("\n" + "=" * 45)
    print(f"  All 6 EDA plots saved to: {OUTPUT_DIR}/")
    print("=" * 45)

    # ── Print correlation insights for report ────────────────────────────────
    print("\nTop correlated feature pairs:")
    corr_pairs = corr.abs().unstack().sort_values(ascending=False)
    corr_pairs = corr_pairs[corr_pairs < 1.0]
    for (f1, f2), val in corr_pairs.head(6).items():
        print(f"  {f1} ↔ {f2}: {val:.3f}")


if __name__ == '__main__':
    run_eda()