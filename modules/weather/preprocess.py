"""Preprocessing and EDA helpers for the weather clustering module."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT_DIR / "data" / "weather_history.csv"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "modules" / "weather" / "reports"
BUNDLE_PATH = MODELS_DIR / "weather_cluster.pkl"

FEATURE_COLUMNS = ["temperature", "humidity", "wind_speed", "rainfall"]
SEED = 42


@dataclass(frozen=True)
class ClusterProfile:
    """Human-readable cluster description plus crop recommendations."""

    name: str
    description: str
    crops: List[str]


def ensure_directories() -> None:
    """Create output directories used by the weather module."""

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def load_weather_data(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the weather history dataset and standardize column names."""

    if not data_path.exists():
        raise FileNotFoundError(
            f"Weather dataset not found: {data_path}. Place weather_history.csv under data/."
        )

    df = pd.read_csv(data_path)
    df.columns = [column.strip().lower().replace(" ", "_") for column in df.columns]
    return df


def align_weather_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce common column-name variations to the required schema."""

    column_map = {
        "temperature": "temperature",
        "temp": "temperature",
        "humidity": "humidity",
        "wind_speed": "wind_speed",
        "windspeed": "wind_speed",
        "wind": "wind_speed",
        "rainfall": "rainfall",
        "rain": "rainfall",
    }

    renamed = {}
    for column in df.columns:
        renamed[column] = column_map.get(column, column)
    df = df.rename(columns=renamed)

    missing = [column for column in FEATURE_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(
            "Weather dataset is missing required columns: " + ", ".join(missing)
        )
    return df


def clean_weather_data(df: pd.DataFrame) -> pd.DataFrame:
    """Convert feature columns to numeric values and impute missing values."""

    df = align_weather_columns(df.copy())
    for column in FEATURE_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
        df[column] = df[column].fillna(df[column].median())
    return df


def save_weather_eda_plots(df: pd.DataFrame, output_dir: Path = REPORTS_DIR) -> List[Path]:
    """Save report-ready plots for the weather dataset."""

    ensure_directories()
    output_dir.mkdir(parents=True, exist_ok=True)

    created_files: List[Path] = []

    # Distribution plots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    for axis, column in zip(axes, FEATURE_COLUMNS):
        axis.hist(df[column], bins=30, color="#1565c0", alpha=0.85)
        axis.set_title(column.replace("_", " ").title())
    plt.tight_layout()
    dist_path = output_dir / "weather_feature_distributions.png"
    plt.savefig(dist_path, dpi=200)
    plt.close(fig)
    created_files.append(dist_path)

    # Correlation heatmap
    fig = plt.figure(figsize=(8, 6))
    corr = df[FEATURE_COLUMNS].corr()
    plt.imshow(corr, cmap="coolwarm", aspect="auto")
    plt.colorbar(label="Correlation")
    plt.xticks(range(len(FEATURE_COLUMNS)), [c.replace("_", " ").title() for c in FEATURE_COLUMNS], rotation=45, ha="right")
    plt.yticks(range(len(FEATURE_COLUMNS)), [c.replace("_", " ").title() for c in FEATURE_COLUMNS])
    plt.title("Weather Feature Correlation")
    plt.tight_layout()
    corr_path = output_dir / "weather_correlation_heatmap.png"
    plt.savefig(corr_path, dpi=200)
    plt.close(fig)
    created_files.append(corr_path)

    return created_files


def infer_cluster_profile(center: Sequence[float]) -> ClusterProfile:
    """Convert a cluster center into a descriptive crop advisory profile."""

    temperature, humidity, wind_speed, rainfall = center

    if rainfall >= 180 or (humidity >= 78 and temperature >= 24):
        return ClusterProfile(
            name="Humid Tropical",
            description="Hot, humid and rain-rich conditions that favor water-loving crops.",
            crops=["Rice", "Banana", "Sugarcane"],
        )
    if rainfall < 60 and humidity < 50:
        return ClusterProfile(
            name="Dry Semi-Arid",
            description="Low-rainfall conditions where drought-tolerant crops perform best.",
            crops=["Millet", "Sorghum", "Cotton"],
        )
    if temperature <= 20 and rainfall <= 120:
        return ClusterProfile(
            name="Cool Temperate",
            description="Mild-to-cool weather suitable for cereal and pulse crops.",
            crops=["Wheat", "Barley", "Pea"],
        )
    if humidity >= 70 and 80 <= rainfall < 180:
        return ClusterProfile(
            name="Monsoon Belt",
            description="Seasonally wet weather with strong monsoon patterns.",
            crops=["Rice", "Jute", "Maize"],
        )
    if wind_speed >= 12 and rainfall < 100:
        return ClusterProfile(
            name="Windy Coastal",
            description="Wind-exposed conditions that reward hardy, adaptable crops.",
            crops=["Coconut", "Cashew", "Groundnut"],
        )
    return ClusterProfile(
        name="Sub-Humid Transition",
        description="Balanced but variable weather where mixed cropping systems work well.",
        crops=["Maize", "Soybean", "Pulses"],
    )


def build_cluster_profiles(centers: np.ndarray) -> Dict[int, Dict[str, object]]:
    """Attach readable names and crop advice to each K-Means cluster."""

    profiles: Dict[int, Dict[str, object]] = {}
    for cluster_id, center in enumerate(centers):
        profile = infer_cluster_profile(center)
        profiles[cluster_id] = {
            "name": profile.name,
            "description": profile.description,
            "crops": profile.crops,
            "center": [float(value) for value in center],
        }
    return profiles
