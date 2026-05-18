"""Training entrypoint for the PlantVillage disease classifier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

from modules.disease.evaluate import evaluate_disease_model
from modules.disease.preprocess import (
    DATA_DIR,
    IMAGE_SIZE,
    MODELS_DIR,
    REPORTS_DIR,
    build_dataset_splits,
    ensure_directories,
    save_class_distribution_plot,
    save_class_names,
    save_sample_grid,
)

MODEL_PATH = MODELS_DIR / "disease_model.h5"
HISTORY_PATH = REPORTS_DIR / "disease_history.json"


def build_disease_model(num_classes: int):
    """Create a MobileNetV2 transfer-learning model for disease classification."""

    inputs = layers.Input(shape=(*IMAGE_SIZE, 3))
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.10)(x)
    x = layers.RandomZoom(0.10)(x)
    x = layers.RandomContrast(0.10)(x)
    if hasattr(layers, "RandomBrightness"):
        x = layers.RandomBrightness(0.10)(x)

    x = layers.Rescaling(1.0 / 255.0)(x)
    x = layers.Lambda(lambda tensor: preprocess_input(tensor * 255.0), name="mobilenet_preprocess")(x)

    base_model = MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_tensor=x,
    )
    base_model.trainable = False

    x = layers.GlobalAveragePooling2D()(base_model.output)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="disease_mobilenetv2")
    return model, base_model


def merge_histories(*histories: Dict[str, List[float]]) -> Dict[str, List[float]]:
    """Concatenate training histories from warm-up and fine-tuning phases."""

    merged: Dict[str, List[float]] = {}
    for history in histories:
        for key, values in history.items():
            merged.setdefault(key, [])
            merged[key].extend([float(value) for value in values])
    return merged


def train_disease_model(
    data_dir: Path = DATA_DIR,
    epochs_warmup: int = 3,
    epochs_finetune: int = 7,
    fine_tune_layers: int = 30,
):
    """Train, fine-tune, and save the disease classifier."""

    ensure_directories()
    print("[Disease] Preparing dataset...")
    train_ds, val_ds, class_names = build_dataset_splits(data_dir=data_dir)
    save_class_names(class_names)

    print(f"[Disease] Found {len(class_names)} classes.")
    print("[Disease] Generating EDA plots...")
    try:
        eda_plot = save_class_distribution_plot(data_dir)
        sample_grid = save_sample_grid(data_dir)
        print(f"[Disease] Saved EDA plots: {eda_plot}, {sample_grid}")
    except Exception as exc:
        print(f"[Disease] EDA plotting skipped: {exc}")

    model, base_model = build_disease_model(num_classes=len(class_names))

    callbacks = [
        ModelCheckpoint(
            MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1),
    ]

    print("[Disease] Stage 1: warm-up training with the backbone frozen...")
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    warmup_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs_warmup,
        callbacks=callbacks,
        verbose=1,
    )

    print("[Disease] Stage 2: fine-tuning the top MobileNetV2 layers...")
    base_model.trainable = True
    for layer in base_model.layers[:-fine_tune_layers]:
        layer.trainable = False
    for layer in base_model.layers[-fine_tune_layers:]:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    finetune_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs_warmup + epochs_finetune,
        initial_epoch=warmup_history.epoch[-1] + 1 if warmup_history.epoch else 0,
        callbacks=callbacks,
        verbose=1,
    )

    merged_history = merge_histories(warmup_history.history, finetune_history.history)
    HISTORY_PATH.write_text(json.dumps(merged_history, indent=2), encoding="utf-8")

    model.save(MODEL_PATH)
    print(f"[Disease] Model saved to {MODEL_PATH}")
    print(f"[Disease] Training history saved to {HISTORY_PATH}")

    metrics = evaluate_disease_model(model_path=MODEL_PATH, data_dir=data_dir)
    print("[Disease] Evaluation summary:")
    print(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the PlantVillage disease model.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--finetune-epochs", type=int, default=7)
    parser.add_argument("--fine-tune-layers", type=int, default=30)
    args = parser.parse_args()

    train_disease_model(
        data_dir=args.data_dir,
        epochs_warmup=args.warmup_epochs,
        epochs_finetune=args.finetune_epochs,
        fine_tune_layers=args.fine_tune_layers,
    )


if __name__ == "__main__":
    main()
