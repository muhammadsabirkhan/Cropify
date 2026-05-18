"""Data loading, preprocessing, and EDA helpers for PlantVillage disease data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data" / "plantvillage"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "modules" / "disease" / "reports"

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42

CLASS_NAMES_PATH = MODELS_DIR / "disease_class_names.json"


def ensure_directories() -> None:
    """Create output folders used by the disease pipeline."""

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def discover_class_names(data_dir: Path = DATA_DIR) -> List[str]:
    """Return sorted class names from the PlantVillage directory structure."""

    if not data_dir.exists():
        return []
    return sorted([item.name for item in data_dir.iterdir() if item.is_dir()])


def save_class_names(class_names: List[str], output_path: Path = CLASS_NAMES_PATH) -> None:
    """Persist class names so the Streamlit page can decode predictions."""

    ensure_directories()
    output_path.write_text(json.dumps(class_names, indent=2), encoding="utf-8")


def load_class_names(output_path: Path = CLASS_NAMES_PATH, data_dir: Path = DATA_DIR) -> List[str]:
    """Load stored class names or infer them from the dataset directory."""

    if output_path.exists():
        return json.loads(output_path.read_text(encoding="utf-8"))
    return discover_class_names(data_dir)


def build_dataset_splits(
    data_dir: Path = DATA_DIR,
    image_size: Tuple[int, int] = IMAGE_SIZE,
    batch_size: int = BATCH_SIZE,
    validation_split: float = 0.2,
    seed: int = SEED,
):
    """Create train and validation datasets from the PlantVillage directory."""

    import tensorflow as tf

    if not data_dir.exists():
        raise FileNotFoundError(
            f"PlantVillage data directory not found: {data_dir}. Place class folders under data/plantvillage before training."
        )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=validation_split,
        subset="training",
        seed=seed,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="int",
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=validation_split,
        subset="validation",
        seed=seed,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="int",
    )

    class_names = list(train_ds.class_names)

    def _normalize(images, labels):
        images = tf.cast(images, tf.float32) / 255.0
        return images, labels

    train_ds = train_ds.map(_normalize, num_parallel_calls=tf.data.AUTOTUNE)
    val_ds = val_ds.map(_normalize, num_parallel_calls=tf.data.AUTOTUNE)

    train_ds = train_ds.cache().shuffle(1000, seed=seed).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.cache().prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds, class_names


def summarize_dataset(data_dir: Path = DATA_DIR) -> Dict[str, int]:
    """Count images per class for reporting and EDA plots."""

    counts: Dict[str, int] = {}
    if not data_dir.exists():
        return counts

    for class_dir in sorted([item for item in data_dir.iterdir() if item.is_dir()]):
        image_count = sum(1 for file in class_dir.iterdir() if file.is_file())
        counts[class_dir.name] = image_count
    return counts


def save_class_distribution_plot(
    data_dir: Path = DATA_DIR,
    output_path: Path | None = None,
) -> Path:
    """Save a bar chart showing the number of images per class."""

    ensure_directories()
    output_path = output_path or (REPORTS_DIR / "disease_class_distribution.png")
    counts = summarize_dataset(data_dir)
    if not counts:
        raise FileNotFoundError("No class folders found for PlantVillage EDA.")

    labels = list(counts.keys())
    values = list(counts.values())

    plt.figure(figsize=(14, 6))
    plt.bar(labels, values, color="#2e7d32")
    plt.xticks(rotation=75, ha="right")
    plt.title("PlantVillage Class Distribution")
    plt.ylabel("Number of Images")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def save_sample_grid(
    data_dir: Path = DATA_DIR,
    output_path: Path | None = None,
    max_classes: int = 8,
) -> Path:
    """Save a compact grid of representative images for the report."""

    ensure_directories()
    output_path = output_path or (REPORTS_DIR / "disease_sample_grid.png")
    if not data_dir.exists():
        raise FileNotFoundError(f"PlantVillage data directory not found: {data_dir}")

    class_dirs = [item for item in sorted(data_dir.iterdir()) if item.is_dir()]
    sample_dirs = class_dirs[:max_classes]
    if not sample_dirs:
        raise ValueError("No disease classes found for sample grid generation.")

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    for axis, class_dir in zip(axes, sample_dirs):
        image_files = [file for file in class_dir.iterdir() if file.is_file()]
        if not image_files:
            axis.axis("off")
            continue
        sample_image = Image.open(image_files[0]).convert("RGB").resize(IMAGE_SIZE)
        axis.imshow(sample_image)
        axis.set_title(class_dir.name[:24], fontsize=9)
        axis.axis("off")

    for axis in axes[len(sample_dirs):]:
        axis.axis("off")

    fig.suptitle("PlantVillage Sample Classes", fontsize=16)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path
