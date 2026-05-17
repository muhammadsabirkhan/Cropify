"""
Module 2 — Fertilizer Recommendation
Step 6: Model Evaluation

Generates:
  - Accuracy, Precision, Recall, F1-Score (weighted avg)
  - Per-class classification report
  - Confusion matrix heatmap
  - Decision Tree visualization (human-readable rules)

How to run:
  python modules/fertilizer/evaluate.py

Prerequisite: run train.py first → models/fertilizer_model.pkl
"""

import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from sklearn.tree import DecisionTreeClassifier, plot_tree
import os

from modules.fertilizer.preprocessing import preprocess

MODEL_PATH  = 'models/fertilizer_model.pkl'
OUTPUT_DIR  = 'notebooks/eda_plots'
os.makedirs(OUTPUT_DIR, exist_ok=True)


def evaluate():
    """Full evaluation with metrics + plots."""

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}\n"
            f"→ Run: python modules/fertilizer/train.py"
        )

    print("Loading fertilizer model and test data...")
    X_train, X_test, y_train, y_test, label_enc = preprocess()
    model  = joblib.load(MODEL_PATH)
    y_pred = model.predict(X_test)

    # ── Core metrics ──────────────────────────────────────────────────────────
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec  = recall_score(   y_test, y_pred, average='weighted', zero_division=0)
    f1   = f1_score(       y_test, y_pred, average='weighted', zero_division=0)

    print("\n" + "=" * 50)
    print("  MODULE 2 FERTILIZER MODEL — EVALUATION")
    print("=" * 50)
    print(f"  Accuracy   : {acc  * 100:.2f}%")
    print(f"  Precision  : {prec * 100:.2f}%")
    print(f"  Recall     : {rec  * 100:.2f}%")
    print(f"  F1 Score   : {f1   * 100:.2f}%")
    print("=" * 50)

    # ── Per-class report ──────────────────────────────────────────────────────
    print("\nPer-Class Classification Report:")
    print(classification_report(
        y_test, y_pred,
        target_names=label_enc.classes_,
        digits=3
    ))

    # ── Confusion matrix ──────────────────────────────────────────────────────
    cm = confusion_matrix(y_test, y_pred)
    n_classes = len(label_enc.classes_)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        xticklabels=label_enc.classes_,
        yticklabels=label_enc.classes_,
        cmap='YlGn',
        linewidths=0.5,
        cbar_kws={'label': 'Count'}
    )
    plt.title('Confusion Matrix — Fertilizer Recommendation', pad=12)
    plt.xlabel('Predicted Label',  fontsize=11)
    plt.ylabel('Actual Label',     fontsize=11)
    plt.xticks(rotation=30, ha='right', fontsize=9)
    plt.yticks(rotation=0,            fontsize=9)
    plt.tight_layout()

    p_cm = f'{OUTPUT_DIR}/09_fert_confusion.png'
    plt.savefig(p_cm, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"\n✓ Confusion matrix saved: {p_cm}")

    # ── Decision Tree visualization (if model is a DT) ────────────────────────
    if isinstance(model, DecisionTreeClassifier):
        _plot_decision_tree(model, label_enc)

    # ── Error analysis ────────────────────────────────────────────────────────
    wrong = (y_pred != y_test).sum()
    print(f"\nError summary:")
    print(f"  Correct   : {len(y_test) - wrong} / {len(y_test)}")
    print(f"  Incorrect : {wrong} / {len(y_test)}")

    # Per-class accuracy
    print("\nPer-class accuracy:")
    for i, fert in enumerate(label_enc.classes_):
        mask    = (y_test == i)
        if mask.sum() == 0:
            continue
        cls_acc = accuracy_score(y_test[mask], y_pred[mask])
        print(f"  {fert:<30} {cls_acc*100:.1f}%  ({mask.sum()} samples)")


def _plot_decision_tree(model: DecisionTreeClassifier, label_enc):
    """Visualizes the Decision Tree for interpretability."""

    FEATURE_NAMES = [
        'Temparature', 'Humidity', 'Moisture',
        'Nitrogen', 'Potassium', 'Phosphorous',
        'Soil Type', 'Crop Type'
    ]

    plt.figure(figsize=(22, 10))
    plot_tree(
        model,
        feature_names=FEATURE_NAMES,
        class_names=label_enc.classes_,
        filled=True,
        rounded=True,
        max_depth=3,           # Show only top 3 levels (full tree is huge)
        fontsize=8,
        impurity=False
    )
    plt.title('Decision Tree (top 3 levels) — Fertilizer Recommendation', pad=12)
    path = f'{OUTPUT_DIR}/10_fert_decision_tree.png'
    plt.savefig(path, dpi=100, bbox_inches='tight')
    plt.show()
    print(f"✓ Decision tree saved: {path}")


if __name__ == '__main__':
    evaluate()