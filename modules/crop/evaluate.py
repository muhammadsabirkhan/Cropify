"""
Module 1 — Crop Recommendation
Step 6: Model Evaluation

Loads the saved model and generates full evaluation:
  - Accuracy, Precision, Recall, F1-Score
  - Per-class classification report
  - Confusion matrix heatmap (22×22)

How to run:
  python modules/crop/evaluate.py

Prerequisite: run train.py first to generate models/crop_model.pkl
"""

import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
import os

from modules.crop.preprocessing import preprocess

MODEL_PATH  = 'models/crop_model.pkl'
OUTPUT_DIR  = 'notebooks/eda_plots'
os.makedirs(OUTPUT_DIR, exist_ok=True)


def evaluate():
    """
    Full evaluation of the saved crop recommendation model.
    Prints metrics and saves confusion matrix plot.
    """

    # ── Load ──────────────────────────────────────────────────────────────────
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}\n"
            f"→ Run modules/crop/train.py first."
        )

    print("Loading model and preprocessing test data...")
    X_train, X_test, y_train, y_test, le = preprocess()
    model = joblib.load(MODEL_PATH)
    y_pred = model.predict(X_test)

    # ── Metrics ───────────────────────────────────────────────────────────────
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec  = recall_score(   y_test, y_pred, average='weighted', zero_division=0)
    f1   = f1_score(       y_test, y_pred, average='weighted', zero_division=0)

    print("\n" + "=" * 45)
    print("  CROP MODEL — EVALUATION RESULTS")
    print("=" * 45)
    print(f"  Accuracy   : {acc  * 100:.2f}%")
    print(f"  Precision  : {prec * 100:.2f}%")
    print(f"  Recall     : {rec  * 100:.2f}%")
    print(f"  F1 Score   : {f1   * 100:.2f}%")
    print("=" * 45)

    # ── Per-class report (copy into report) ───────────────────────────────────
    print("\nPer-Class Classification Report:")
    print(classification_report(
        y_test, y_pred,
        target_names=le.classes_,
        digits=3
    ))

    # ── Confusion matrix ──────────────────────────────────────────────────────
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(18, 14))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        xticklabels=le.classes_,
        yticklabels=le.classes_,
        cmap='YlGn',
        linewidths=0.4,
        linecolor='white',
        cbar_kws={'label': 'Count'}
    )
    plt.title('Confusion Matrix — Crop Recommendation Model', fontsize=13, pad=15)
    plt.xlabel('Predicted Label',  fontsize=11)
    plt.ylabel('Actual Label',     fontsize=11)
    plt.xticks(rotation=45, ha='right', fontsize=9)
    plt.yticks(rotation=0,            fontsize=9)
    plt.tight_layout()

    path = f'{OUTPUT_DIR}/08_confusion_matrix.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"\n✓ Confusion matrix saved: {path}")

    # ── Error analysis ────────────────────────────────────────────────────────
    incorrect = (y_pred != y_test).sum()
    total     = len(y_test)
    print(f"\nError analysis:")
    print(f"  Correct:   {total - incorrect} / {total}")
    print(f"  Incorrect: {incorrect} / {total}")

    if incorrect > 0:
        print("\nMost confused pairs (model prediction → actual label):")
        from collections import Counter
        confused_pairs = Counter()
        for actual, pred in zip(y_test, y_pred):
            if actual != pred:
                confused_pairs[(le.classes_[actual],
                                le.classes_[pred])] += 1
        for (actual, pred), count in confused_pairs.most_common(5):
            print(f"  {actual:<20} → {pred:<20} ({count} times)")


if __name__ == '__main__':
    evaluate()