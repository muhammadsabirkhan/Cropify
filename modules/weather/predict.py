"""Prediction helpers for the weather clustering module."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import joblib
import numpy as np
import plotly.graph_objects as go

from modules.weather.preprocess import BUNDLE_PATH, FEATURE_COLUMNS


def load_weather_bundle(bundle_path: Path = BUNDLE_PATH):
    """Load the serialized scaler, K-Means model, and PCA artifacts."""

    if not bundle_path.exists():
        raise FileNotFoundError(
            f"Weather model bundle not found: {bundle_path}. Run modules/weather/train.py first."
        )
    return joblib.load(bundle_path)


def predict_weather_cluster(
    temperature: float,
    humidity: float,
    wind_speed: float,
    rainfall: float,
    bundle: Dict[str, object],
) -> Dict[str, object]:
    """Predict the nearest cluster and expose the descriptive advisory profile."""

    features = np.array([[temperature, humidity, wind_speed, rainfall]], dtype=float)
    scaler = bundle["scaler"]
    kmeans = bundle["kmeans"]
    pca = bundle["pca"]

    scaled = scaler.transform(features)
    cluster_id = int(kmeans.predict(scaled)[0])
    projected_point = pca.transform(scaled)[0]

    profile = bundle["cluster_profiles"][cluster_id]
    return {
        "cluster_id": cluster_id,
        "cluster_name": profile["name"],
        "description": profile["description"],
        "recommended_crops": profile["crops"],
        "projected_point": projected_point,
        "scaled_point": scaled[0],
    }


def build_weather_scatter_figure(bundle: Dict[str, object], projected_point: Sequence[float]):
    """Create a PCA scatter plot with the user's point highlighted."""

    pca_points = np.asarray(bundle["pca_points"])
    labels = np.asarray(bundle["labels"])
    centroids_pca = np.asarray(bundle["centroids_pca"])

    fig = go.Figure()
    for cluster_id in sorted(np.unique(labels)):
        mask = labels == cluster_id
        fig.add_trace(
            go.Scatter(
                x=pca_points[mask, 0],
                y=pca_points[mask, 1],
                mode="markers",
                marker=dict(size=6),
                name=f"Cluster {cluster_id}",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=centroids_pca[:, 0],
            y=centroids_pca[:, 1],
            mode="markers",
            marker=dict(size=16, symbol="x", color="black"),
            name="Centroids",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[projected_point[0]],
            y=[projected_point[1]],
            mode="markers",
            marker=dict(size=18, symbol="star", color="#d32f2f"),
            name="Your point",
        )
    )

    fig.update_layout(
        title="Weather Clusters in PCA Space",
        xaxis_title="PCA 1",
        yaxis_title="PCA 2",
        legend_title="Legend",
        height=650,
        template="plotly_white",
    )
    return fig
