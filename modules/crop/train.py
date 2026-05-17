"""
Module 1 — Crop Recommendation
Step 5: Model Training & Hyperparameter Tuning

Trains 5 ML algorithms and compares them:
  1. Logistic Regression  — linear baseline
  2. Random Forest        — ensemble of decision trees
  3. KNN                  — distance-based
  4. SVM (RBF kernel)     — margin-based classifier
  5. Naive Bayes          — probabilistic baseline

Then runs GridSearchCV on the best model for tuning.
Saves the best model to models/crop_model.pkl

How to run:
  python modules/crop/train.py

Typical results on this dataset:
  Random Forest → 99%+, SVM → 97%+, KNN → 96%+
"""

import os
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score

# Import our preprocessing pipeline (runs automatically)
from modules.crop.preprocessing import preprocess

MODEL_PATH = 'models/crop_model.pkl'
os.makedirs('models', exist_ok=True)


def train_all_models():
    """
    Trains all 5 models, prints a comparison table,
    then tunes and saves the best one.
    """

    print("Loading and preprocessing data...")
    X_train, X_test, y_train, y_test, le = preprocess()

    # ─────────────────────────────────────────────────────────────────────────
    # Define 5 models with sensible default parameters
    # ─────────────────────────────────────────────────────────────────────────
    models = {
        'Logistic Regression': LogisticRegression(
            max_iter=1000,
            solver='lbfgs',        # lbfgs handles multiclass automatically
            random_state=42        # multi_class removed in sklearn 1.5+
        ),

        'Random Forest': RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_split=2,
            random_state=42,
            n_jobs=-1           # Use all CPU cores
        ),

        'KNN': KNeighborsClassifier(
            n_neighbors=5,
            metric='euclidean',
            weights='distance'  # Closer neighbors vote more
        ),

        'SVM (RBF)': SVC(
            kernel='rbf',
            C=10,
            gamma='scale',
            probability=True,   # Needed for predict_proba() in Streamlit
            random_state=42
        ),

        'Naive Bayes': GaussianNB()
    }

    # ─────────────────────────────────────────────────────────────────────────
    # Train each model, evaluate, and store results
    # ─────────────────────────────────────────────────────────────────────────
    results = {}
    print("\nTraining 5 models...\n")

    for name, model in models.items():
        print(f"  [{name}]")
        model.fit(X_train, y_train)

        train_acc = accuracy_score(y_train, model.predict(X_train))
        test_acc  = accuracy_score(y_test,  model.predict(X_test))

        # 5-fold cross-validation score (more reliable than single test split)
        cv_scores = cross_val_score(model, X_train, y_train,
                                    cv=5, scoring='accuracy', n_jobs=-1)

        results[name] = {
            'model':     model,
            'train_acc': round(train_acc * 100, 2),
            'test_acc':  round(test_acc  * 100, 2),
            'cv_mean':   round(cv_scores.mean() * 100, 2),
            'cv_std':    round(cv_scores.std()  * 100, 2),
        }
        print(f"    Train: {train_acc*100:.2f}%  "
              f"Test: {test_acc*100:.2f}%  "
              f"CV: {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")

    # ─────────────────────────────────────────────────────────────────────────
    # Print comparison table (copy this into your report)
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 68)
    print(f"  {'Model':<25} {'Train%':>7} {'Test%':>7} {'CV Mean%':>9} {'CV ± ':>7}")
    print("  " + "-" * 64)
    for name, r in results.items():
        print(f"  {name:<25} {r['train_acc']:>6}%  "
              f"{r['test_acc']:>6}%  "
              f"{r['cv_mean']:>8}%  "
              f"±{r['cv_std']:>5}%")
    print("=" * 68)

    # ─────────────────────────────────────────────────────────────────────────
    # Select the best model by test accuracy
    # ─────────────────────────────────────────────────────────────────────────
    best_name  = max(results, key=lambda k: results[k]['test_acc'])
    best_model = results[best_name]['model']
    print(f"\nBest model before tuning: {best_name} "
          f"({results[best_name]['test_acc']}% test accuracy)")

    return results, X_train, X_test, y_train, y_test


def tune_random_forest(X_train, X_test, y_train, y_test):
    """
    GridSearchCV hyperparameter tuning on Random Forest.
    Tries 3×3×2 = 18 parameter combinations × 5 folds = 90 fits.

    Key parameters:
      n_estimators: More trees → better accuracy but slower
      max_depth: Deeper → more complex, risk of overfitting
      min_samples_split: Higher → simpler trees, less overfitting
    """

    print("\nRunning GridSearchCV on Random Forest (this may take 1-2 min)...")

    param_grid = {
        'n_estimators':      [100, 200, 300],
        'max_depth':         [None, 10, 20],
        'min_samples_split': [2, 5]
    }

    grid_search = GridSearchCV(
        estimator=RandomForestClassifier(random_state=42, n_jobs=-1),
        param_grid=param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1,
        refit=True          # Automatically refit best params on full train set
    )
    grid_search.fit(X_train, y_train)

    best_params = grid_search.best_params_
    best_cv_acc = round(grid_search.best_score_ * 100, 2)
    best_model  = grid_search.best_estimator_
    test_acc    = round(accuracy_score(y_test, best_model.predict(X_test)) * 100, 2)

    print(f"\nBest parameters:   {best_params}")
    print(f"Best CV accuracy:  {best_cv_acc}%")
    print(f"Test accuracy:     {test_acc}%")

    joblib.dump(best_model, MODEL_PATH)
    print(f"\n✓ Tuned model saved → {MODEL_PATH}")

    return best_model


if __name__ == '__main__':
    results, X_train, X_test, y_train, y_test = train_all_models()

    print("\nProceeding with hyperparameter tuning on Random Forest...")
    best_model = tune_random_forest(X_train, X_test, y_train, y_test)