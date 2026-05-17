"""
Module 2 — Fertilizer Recommendation
Step 5: Model Training (3 Algorithms + GridSearchCV)

Trains 3 tree-based classifiers:
  1. Random Forest          — ensemble of decision trees (bagging)
  2. Decision Tree          — single tree, interpretable
  3. Gradient Boosting      — sequential trees, each fixing previous errors

Why tree-based for fertilizer recommendation?
  - Handles BOTH numeric and encoded categorical features well
  - Non-linear relationships (crop × soil × nutrient interactions)
  - RF & GBM are robust to outliers and feature scales
  - Decision Tree gives a human-readable explanation of the recommendation

GridSearchCV is applied to the best model for hyperparameter tuning.
Best model saved to: models/fertilizer_model.pkl

How to run:
  python modules/fertilizer/train.py
"""

import os
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score

from modules.fertilizer.preprocessing import preprocess

MODEL_PATH = 'models/fertilizer_model.pkl'
os.makedirs('models', exist_ok=True)


def train_all_models():
    """Train all 3 models and return comparison results."""

    print("Loading and preprocessing fertilizer data...")
    X_train, X_test, y_train, y_test, label_enc = preprocess()

    # ─────────────────────────────────────────────────────────────────────────
    # Define 3 tree-based models
    #
    # Random Forest:
    #   - Trains 200 trees on random subsets of data and features
    #   - Final prediction = majority vote across all 200 trees
    #   - Pros: robust, parallel, rarely overfits with enough trees
    #
    # Decision Tree:
    #   - Single tree: splits data on the most informative feature at each node
    #   - Pros: fast, interpretable (can be visualized)
    #   - Cons: prone to overfitting (high variance)
    #
    # Gradient Boosting:
    #   - Trains trees SEQUENTIALLY: each tree corrects errors of the previous
    #   - Uses gradient descent in function space
    #   - Pros: very high accuracy, handles class imbalance well
    #   - Cons: slower to train, more hyperparameters
    # ─────────────────────────────────────────────────────────────────────────
    models = {
        'Random Forest': RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_split=2,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'  # Extra protection for any class imbalance
        ),

        'Decision Tree': DecisionTreeClassifier(
            max_depth=15,            # Limit depth to prevent overfitting
            min_samples_split=5,
            criterion='gini',        # Gini impurity for split quality
            random_state=42,
            class_weight='balanced'
        ),

        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.1,       # Step size for each tree's correction
            max_depth=5,
            subsample=0.8,           # Use 80% of samples per tree (adds variance)
            random_state=42
        )
    }

    results = {}
    print("\nTraining 3 tree-based models...\n")

    for name, model in models.items():
        print(f"  [{name}]")
        model.fit(X_train, y_train)

        train_acc  = accuracy_score(y_train, model.predict(X_train))
        test_acc   = accuracy_score(y_test,  model.predict(X_test))
        cv_scores  = cross_val_score(model, X_train, y_train,
                                     cv=5, scoring='accuracy', n_jobs=-1)

        results[name] = {
            'model':     model,
            'train_acc': round(train_acc  * 100, 2),
            'test_acc':  round(test_acc   * 100, 2),
            'cv_mean':   round(cv_scores.mean() * 100, 2),
            'cv_std':    round(cv_scores.std()  * 100, 2),
        }
        print(f"    Train: {train_acc*100:.2f}%  "
              f"Test: {test_acc*100:.2f}%  "
              f"CV: {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")

    # ── Comparison table (for report) ─────────────────────────────────────────
    print("\n" + "=" * 72)
    print(f"  MODULE 2 — MODEL COMPARISON TABLE")
    print(f"  {'Model':<25} {'Train%':>7} {'Test%':>7} {'CV Mean%':>9} {'CV ±':>7}")
    print("  " + "-" * 68)
    for name, r in results.items():
        marker = " ← BEST" if r['test_acc'] == max(v['test_acc'] for v in results.values()) else ""
        print(f"  {name:<25} {r['train_acc']:>6}%  "
              f"{r['test_acc']:>6}%  "
              f"{r['cv_mean']:>8}%  "
              f"±{r['cv_std']:>5}%{marker}")
    print("=" * 72)

    best_name  = max(results, key=lambda k: results[k]['test_acc'])
    best_model = results[best_name]['model']
    print(f"\nBest model: {best_name} ({results[best_name]['test_acc']}% test accuracy)")

    return results, X_train, X_test, y_train, y_test


def tune_gradient_boosting(X_train, X_test, y_train, y_test):
    """
    GridSearchCV tuning on Gradient Boosting Classifier.

    Key parameters to tune:
      n_estimators  : More trees → more accurate but slower
      learning_rate : Lower = more trees needed, higher = risk overfitting
      max_depth     : Tree depth — deeper = more complex model
    """

    print("\nRunning GridSearchCV on Gradient Boosting (2-4 min)...")

    param_grid = {
        'n_estimators':  [100, 200, 300],
        'learning_rate': [0.05, 0.1, 0.2],
        'max_depth':     [3, 5, 7]
    }

    grid_search = GridSearchCV(
        estimator=GradientBoostingClassifier(
            subsample=0.8, random_state=42
        ),
        param_grid=param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1,
        refit=True
    )
    grid_search.fit(X_train, y_train)

    best_params  = grid_search.best_params_
    best_cv_acc  = round(grid_search.best_score_ * 100, 2)
    best_model   = grid_search.best_estimator_
    final_test   = round(accuracy_score(y_test, best_model.predict(X_test)) * 100, 2)

    print(f"\n  Best parameters  : {best_params}")
    print(f"  Best CV accuracy : {best_cv_acc}%")
    print(f"  Final test acc   : {final_test}%")

    joblib.dump(best_model, MODEL_PATH)
    print(f"\n✓ Tuned model saved → {MODEL_PATH}")

    return best_model


if __name__ == '__main__':
    results, X_train, X_test, y_train, y_test = train_all_models()
    tune_gradient_boosting(X_train, X_test, y_train, y_test)