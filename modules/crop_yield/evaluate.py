"""
Module 3 — Crop Yield Prediction
Step 6: Model Evaluation

Regression metrics generated:
  - MAE, MSE, RMSE, R² Score
  - Actual vs Predicted scatter plot
  - Residual distribution plot
  - Prediction error by crop (bar chart)

Run with:
  python -m modules.yield.evaluate
"""

import os
import sys
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (mean_absolute_error,
                              mean_squared_error, r2_score)

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from modules.crop_yield.preprocessing import preprocess

MODEL_PATH = 'models/yield_model.pkl'
OUTPUT_DIR = 'notebooks/eda_plots'
os.makedirs(OUTPUT_DIR, exist_ok=True)
GREEN = '#3B6D11'


def evaluate():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}\n"
            f"→ Run: python -m modules.yield.train"
        )

    print("Loading yield model and test data...")
    (X_train, X_test, y_train, y_test,
     feature_names, *_) = preprocess()

    model  = joblib.load(MODEL_PATH)
    y_pred = model.predict(X_test)

    # ── Core regression metrics ───────────────────────────────────────────────
    mae  = mean_absolute_error(y_test, y_pred)
    mse  = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_test, y_pred)

    # Convert back from log scale for human-readable MAE/RMSE
    mae_orig  = mean_absolute_error(np.expm1(y_test), np.expm1(y_pred))
    rmse_orig = np.sqrt(mean_squared_error(np.expm1(y_test), np.expm1(y_pred)))

    print("\n" + "=" * 52)
    print("  MODULE 3 YIELD MODEL — EVALUATION RESULTS")
    print("=" * 52)
    print(f"  [Log-scale metrics]")
    print(f"  MAE   : {mae:.4f}")
    print(f"  MSE   : {mse:.4f}")
    print(f"  RMSE  : {rmse:.4f}")
    print(f"  R²    : {r2:.4f}  ({r2*100:.2f}% variance explained)")
    print(f"\n  [Original scale — kg/ha]")
    print(f"  MAE   : {mae_orig:.2f} kg/ha")
    print(f"  RMSE  : {rmse_orig:.2f} kg/ha")
    print("=" * 52)

    # ── PLOT 1: Actual vs Predicted scatter ───────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle('Crop Yield Model — Evaluation Plots', fontsize=13)

    axes[0].scatter(y_test, y_pred, alpha=0.3, s=12, color=GREEN)
    lims = [min(y_test.min(), y_pred.min()),
            max(y_test.max(), y_pred.max())]
    axes[0].plot(lims, lims, 'r--', linewidth=1.5, label='Perfect prediction')
    axes[0].set_xlabel('Actual log(Yield)')
    axes[0].set_ylabel('Predicted log(Yield)')
    axes[0].set_title(f'Actual vs Predicted  (R²={r2:.3f})')
    axes[0].legend()

    # ── PLOT 2: Residuals distribution ────────────────────────────────────────
    residuals = y_test - y_pred
    axes[1].hist(residuals, bins=50, color='#0F6E56',
                 edgecolor='white', alpha=0.85)
    axes[1].axvline(0, color='red', linestyle='--',
                    linewidth=1.5, label='Zero error')
    axes[1].axvline(residuals.mean(), color='orange',
                    linestyle='--', linewidth=1.2,
                    label=f'Mean: {residuals.mean():.3f}')
    axes[1].set_xlabel('Residual (Actual - Predicted)')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Residual Distribution')
    axes[1].legend()

    plt.tight_layout()
    p = f'{OUTPUT_DIR}/08_yield_evaluation.png'
    plt.savefig(p, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"\n✓ Evaluation plots saved: {p}")

    # ── R² interpretation ─────────────────────────────────────────────────────
    print(f"\nR² Interpretation:")
    if r2 >= 0.9:
        print(f"  {r2:.2f} → Excellent fit. Model explains {r2*100:.1f}% of yield variance.")
    elif r2 >= 0.75:
        print(f"  {r2:.2f} → Good fit. Suitable for practical yield advisory.")
    elif r2 >= 0.5:
        print(f"  {r2:.2f} → Moderate fit. Consider adding more features.")
    else:
        print(f"  {r2:.2f} → Weak fit. Yield is hard to predict from these features alone.")


if __name__ == '__main__':
    evaluate()