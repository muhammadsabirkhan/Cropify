"""Evaluation and reporting utilities for the disease classifier."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from modules.disease.preprocess import DATA_DIR, REPORTS_DIR, build_dataset_splits, ensure_directories
from modules.disease.predict import load_disease_assets


def _save_training_curves(history: Dict[str, List[float]], output_path: Path) -> Path:
    """Save loss and accuracy curves for the training report."""

    epochs = range(1, len(history.get("loss", [])) + 1)
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history.get("loss", []), label="Train Loss")
    plt.plot(epochs, history.get("val_loss", []), label="Validation Loss")
    plt.title("Disease Model Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history.get("accuracy", []), label="Train Accuracy")
    plt.plot(epochs, history.get("val_accuracy", []), label="Validation Accuracy")
    plt.title("Disease Model Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def _save_confusion_matrix(cm: np.ndarray, output_path: Path) -> Path:
    """Save a confusion matrix heatmap."""

    plt.figure(figsize=(14, 12))
    sns.heatmap(cm, cmap="Blues", square=True, cbar=False)
    plt.title("Disease Classification Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("True Class")
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def evaluate_disease_model(
    model_path: Path | None = None,
    data_dir: Path = DATA_DIR,
) -> Dict[str, object]:
    """Evaluate the trained model and generate PNG + text reports."""

    ensure_directories()
    model, class_names = load_disease_assets(model_path=model_path or None) if model_path else load_disease_assets()
    _, val_ds, _ = build_dataset_splits(data_dir=data_dir)

    y_true: List[int] = []
    y_pred: List[int] = []

    for batch_images, batch_labels in val_ds:
        predictions = model.predict(batch_images, verbose=0)
        y_true.extend(batch_labels.numpy().tolist())
        y_pred.extend(np.argmax(predictions, axis=1).tolist())

    report = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    report_path = REPORTS_DIR / "disease_classification_report.txt"
    report_path.write_text(report, encoding="utf-8")

    history_path = REPORTS_DIR / "disease_history.json"
    history = {}
    if history_path.exists():
        history = json.loads(history_path.read_text(encoding="utf-8"))

    curves_path = REPORTS_DIR / "disease_training_curves.png"
    if history:
        _save_training_curves(history, curves_path)

    cm_path = REPORTS_DIR / "disease_confusion_matrix.png"
    _save_confusion_matrix(cm, cm_path)

    accuracy = float(np.mean(np.array(y_true) == np.array(y_pred))) if y_true else 0.0

    summary = {
        "accuracy": accuracy,
        "classification_report_path": str(report_path),
        "confusion_matrix_path": str(cm_path),
        "training_curves_path": str(curves_path) if history else None,
    }
    (REPORTS_DIR / "disease_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
