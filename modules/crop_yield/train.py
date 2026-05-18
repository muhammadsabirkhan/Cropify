"""
Module 3 — Crop Yield Prediction
Step 5: Model Training (3 Regression Algorithms)

Trains 3 regression models:
  1. Linear Regression       — simple linear baseline
  2. Random Forest Regressor — non-linear ensemble (bagging)
  3. Gradient Boosting Reg.  — sequential correction ensemble

Evaluation metrics for REGRESSION (different from classification!):
  MAE   — Mean Absolute Error    : avg error in same units as yield
  MSE   — Mean Squared Error     : penalizes large errors more
  RMSE  — Root MSE               : same units as yield (most intuitive)
  R²    — Coefficient of Determination: 1.0 = perfect, 0 = baseline mean

GridSearchCV tunes the best model.
Saved: models/yield_model.pkl

Run with:
  python -m modules.yield.train
"""

import os
import sys
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score)

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from modules.crop_yield.preprocessing import preprocess

MODEL_PATH = 'models/yield_model.pkl'
os.makedirs('models', exist_ok=True)


def evaluate_regression(y_true, y_pred, label=''):
    """
    Returns MAE, MSE, RMSE, R² for a set of predictions.
    Note: y values are log-transformed, so we expm1 back for MAE/RMSE.
    """
    mae  = mean_absolute_error(y_true, y_pred)
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_true, y_pred)
    return {'MAE': round(mae,4), 'MSE': round(mse,4),
            'RMSE': round(rmse,4), 'R2': round(r2,4)}


def train_all_models():
    """Train all 3 regression models and compare."""

    print("Loading and preprocessing yield data...")
    (X_train, X_test, y_train, y_test,
     feature_names, crop_enc, season_enc, state_enc) = preprocess()

    # ─────────────────────────────────────────────────────────────────────────
    # Define 3 regression models
    #
    # Linear Regression:
    #   - Fits a straight line/hyperplane through data
    #   - Fast, interpretable, good baseline
    #   - Assumption: linear relationship between features and yield
    #
    # Random Forest Regressor:
    #   - Same as classification RF but predicts average of leaf values
    #   - Handles non-linear relationships, feature interactions
    #   - Robust to outliers and noisy features
    #
    # Gradient Boosting Regressor:
    #   - Builds trees sequentially, each minimizing residual errors
    #   - Usually most accurate for tabular regression
    #   - More hyperparameters to tune
    # ─────────────────────────────────────────────────────────────────────────
    models = {
        'Linear Regression': LinearRegression(
            fit_intercept=True,
            n_jobs=-1
        ),

        'Random Forest': RandomForestRegressor(
            n_estimators=200,
            max_depth=None,
            min_samples_split=2,
            random_state=42,
            n_jobs=-1
        ),

        'Gradient Boosting': GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=5,
            subsample=0.8,
            random_state=42
        )
    }

    results = {}
    print("\nTraining 3 regression models...\n")

    for name, model in models.items():
        print(f"  [{name}]")
        model.fit(X_train, y_train)

        train_metrics = evaluate_regression(y_train, model.predict(X_train))
        test_metrics  = evaluate_regression(y_test,  model.predict(X_test))

        # Cross-validation R² score
        cv_r2 = cross_val_score(model, X_train, y_train,
                                cv=5, scoring='r2', n_jobs=-1)

        results[name] = {
            'model':  model,
            'train':  train_metrics,
            'test':   test_metrics,
            'cv_r2':  round(cv_r2.mean(), 4),
            'cv_std': round(cv_r2.std(),  4),
        }

        print(f"    Train → MAE:{train_metrics['MAE']:.4f}  "
              f"RMSE:{train_metrics['RMSE']:.4f}  R²:{train_metrics['R2']:.4f}")
        print(f"    Test  → MAE:{test_metrics['MAE']:.4f}  "
              f"RMSE:{test_metrics['RMSE']:.4f}  R²:{test_metrics['R2']:.4f}")
        print(f"    CV R² : {cv_r2.mean():.4f} ± {cv_r2.std():.4f}\n")

    # ── Comparison table (paste into report) ──────────────────────────────────
    print("=" * 78)
    print(f"  MODULE 3 — REGRESSION MODEL COMPARISON")
    print(f"  {'Model':<25} {'MAE':>8} {'RMSE':>8} {'R²':>8} {'CV R²':>9} {'CV ±':>7}")
    print("  " + "-" * 73)
    for name, r in results.items():
        best = r['test']['R2'] == max(v['test']['R2'] for v in results.values())
        marker = "  ← BEST" if best else ""
        print(f"  {name:<25}"
              f" {r['test']['MAE']:>8.4f}"
              f" {r['test']['RMSE']:>8.4f}"
              f" {r['test']['R2']:>8.4f}"
              f" {r['cv_r2']:>9.4f}"
              f" ±{r['cv_std']:>5.4f}{marker}")
    print("=" * 78)

    best_name  = max(results, key=lambda k: results[k]['test']['R2'])
    best_model = results[best_name]['model']
    print(f"\nBest model: {best_name}  (R² = {results[best_name]['test']['R2']:.4f})")

    return results, X_train, X_test, y_train, y_test


def tune_gradient_boosting(X_train, X_test, y_train, y_test):
    """GridSearchCV tuning on Gradient Boosting Regressor."""

    print("\nRunning GridSearchCV on Gradient Boosting (2-4 min)...")

    param_grid = {
        'n_estimators':  [100, 200, 300],
        'learning_rate': [0.05, 0.1, 0.15],
        'max_depth':     [3, 5, 7],
    }

    grid = GridSearchCV(
        estimator=GradientBoostingRegressor(
            subsample=0.8, random_state=42
        ),
        param_grid=param_grid,
        cv=5,
        scoring='r2',
        n_jobs=-1,
        verbose=1,
        refit=True
    )
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    test_r2    = r2_score(y_test, best_model.predict(X_test))

    print(f"\n  Best params : {grid.best_params_}")
    print(f"  Best CV R²  : {grid.best_score_:.4f}")
    print(f"  Test R²     : {test_r2:.4f}")

    joblib.dump(best_model, MODEL_PATH)
    print(f"\n✓ Tuned model saved → {MODEL_PATH}")

    return best_model


if __name__ == '__main__':
    results, X_train, X_test, y_train, y_test = train_all_models()
    tune_gradient_boosting(X_train, X_test, y_train, y_test)