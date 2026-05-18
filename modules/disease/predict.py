"""Prediction helpers for the PlantVillage disease classifier."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

from modules.disease.preprocess import CLASS_NAMES_PATH, IMAGE_SIZE, MODELS_DIR, load_class_names

try:
    import tensorflow as tf
except ImportError as exc:  # pragma: no cover - surfaced in runtime if deps are missing
    tf = None  # type: ignore[assignment]
    TF_IMPORT_ERROR = exc
else:
    TF_IMPORT_ERROR = None

MODEL_PATH = MODELS_DIR / "disease_model.h5"


def load_disease_assets(
    model_path: Path = MODEL_PATH,
    class_names_path: Path = CLASS_NAMES_PATH,
):
    """Load the trained Keras model and the class-name metadata."""

    if tf is None:
        raise ImportError(
            "TensorFlow is not installed. Install the project requirements before using Module 4."
        ) from TF_IMPORT_ERROR

    if not model_path.exists():
        raise FileNotFoundError(
            f"Disease model not found: {model_path}. Run modules/disease/train.py first."
        )

    model = tf.keras.models.load_model(model_path)
    class_names = load_class_names(class_names_path)
    if not class_names:
        raise FileNotFoundError(
            "Disease class metadata is missing. Train the model so class names can be saved."
        )
    return model, class_names


def preprocess_image_from_bytes(image_bytes: bytes) -> np.ndarray:
    """Load, resize, and normalize a user-uploaded image."""

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize(IMAGE_SIZE)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return np.expand_dims(array, axis=0)


def predict_disease_from_bytes(
    model,
    class_names: List[str],
    image_bytes: bytes,
    top_k: int = 3,
) -> Dict[str, object]:
    """Predict the most likely disease class for a single image."""

    input_tensor = preprocess_image_from_bytes(image_bytes)
    probabilities = model.predict(input_tensor, verbose=0)[0]
    ranked_indices = np.argsort(probabilities)[::-1][:top_k]

    top_predictions = [
        {
            "class_name": class_names[index],
            "confidence": float(probabilities[index] * 100.0),
        }
        for index in ranked_indices
    ]

    best_prediction = top_predictions[0]
    return {
        "predicted_class": best_prediction["class_name"],
        "confidence": best_prediction["confidence"],
        "top_predictions": top_predictions,
    }


def get_treatment_guidance(disease_name: str) -> str:
    """Return a concise treatment card based on disease keywords."""

    disease = disease_name.lower()

    guidance_table = [
        ("healthy", "No visible disease detected. Continue regular scouting, balanced nutrition, and proper irrigation."),
        ("bacterial", "Remove infected leaves, disinfect tools, avoid overhead watering, and seek copper-based control advice if symptoms spread."),
        ("blight", "Improve airflow, remove affected foliage, rotate crops, and follow fungicide guidance from a local agronomist."),
        ("rust", "Remove heavily infected tissue and consider fungicide treatment early to slow spore spread."),
        ("mildew", "Reduce humidity around the canopy, prune crowded growth, and apply a recommended fungicide if needed."),
        ("spot", "Remove infected leaves, avoid wetting foliage, and monitor nearby plants for rapid spread."),
        ("rot", "Improve drainage, avoid overwatering, and remove decayed tissue to stop the infection cycle."),
        ("mosaic", "Isolate affected plants, control insect vectors, and replant with certified healthy material."),
        ("curl", "Manage aphids or whiteflies, remove infected material, and maintain consistent moisture."),
        ("wilt", "Check for vascular disease, improve soil drainage, and destroy severely infected plants if recommended."),
        ("scab", "Sanitize fallen debris and use preventive fungicide strategies during vulnerable growth stages."),
    ]

    for keyword, advice in guidance_table:
        if keyword in disease:
            return advice

    return "Inspect the crop daily, remove suspicious leaves, avoid leaf wetness, and consult a local extension officer for a crop-specific treatment plan."
