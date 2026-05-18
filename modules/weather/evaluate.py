"""Evaluation and visualization utilities for the weather clustering module."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score

from modules.weather.preprocess import REPORTS_DIR, ensure_directories


def evaluate_kmeans_candidates(
    x_scaled: np.ndarray,
    k_values: Sequence[int],
    random_state: int = 42,
) -> List[Dict[str, float]]:
    """Return inertia and silhouette statistics for a range of K values."""

    results: List[Dict[str, float]] = []
    for k in k_values:
        if k < 2 or k >= len(x_scaled):
            continue
        model = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = model.fit_predict(x_scaled)
        results.append(
            {
                "k": float(k),
                "inertia": float(model.inertia_),
                "silhouette": float(silhouette_score(x_scaled, labels)),
            }
        )
    return results


def plot_k_search_results(results: List[Dict[str, float]], output_path: Path) -> Path:
    """Save elbow and silhouette plots for the K-Means search."""

    ensure_directories()
    if not results:
        raise ValueError("No K-Means candidate results were provided.")

    ks = [result["k"] for result in results]
    inertia = [result["inertia"] for result in results]
    silhouette = [result["silhouette"] for result in results]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(ks, inertia, marker="o", color="#1565c0")
    axes[0].set_title("Elbow Method")
    axes[0].set_xlabel("Number of clusters")
    axes[0].set_ylabel("Inertia")

    axes[1].plot(ks, silhouette, marker="o", color="#2e7d32")
    axes[1].set_title("Silhouette Score")
    axes[1].set_xlabel("Number of clusters")
    axes[1].set_ylabel("Silhouette")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def compare_dbscan(
    x_scaled: np.ndarray,
    eps_values: Sequence[float] | None = None,
    min_samples: int = 8,
) -> Dict[str, float]:
    """Evaluate DBSCAN across a small epsilon search window."""

    eps_values = eps_values or np.linspace(0.3, 1.5, 13)
    best_result = {
        "eps": 0.0,
        "clusters": 0.0,
        "noise_ratio": 1.0,
        "silhouette": -1.0,
    }

    for eps in eps_values:
        model = DBSCAN(eps=float(eps), min_samples=min_samples)
        labels = model.fit_predict(x_scaled)
        unique_labels = set(labels)
        cluster_count = len(unique_labels - {-1})
        noise_ratio = float(np.mean(labels == -1))

        if cluster_count < 2:
            continue

        valid_points = labels != -1
        if valid_points.sum() < 3:
            continue

        score = float(silhouette_score(x_scaled[valid_points], labels[valid_points]))
        if score > best_result["silhouette"]:
            best_result = {
                "eps": float(eps),
                "clusters": float(cluster_count),
                "noise_ratio": noise_ratio,
                "silhouette": score,
            }

    return best_result


def plot_cluster_pca(
    pca_points: np.ndarray,
    labels: np.ndarray,
    centroids_pca: np.ndarray,
    output_path: Path,
) -> Path:
    """Save a 2D PCA cluster visualization for the report."""

    ensure_directories()
    fig = plt.figure(figsize=(10, 8))
    unique_labels = sorted(set(labels.tolist()))

    for cluster_id in unique_labels:
        cluster_points = pca_points[labels == cluster_id]
        plt.scatter(
            cluster_points[:, 0],
            cluster_points[:, 1],
            s=16,
            alpha=0.7,
            label=f"Cluster {cluster_id}",
        )

    plt.scatter(
        centroids_pca[:, 0],
        centroids_pca[:, 1],
        marker="X",
        s=220,
        color="black",
        label="Centroids",
        edgecolor="white",
    )
    plt.title("Weather Clusters in PCA Space")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def evaluate_weather_artifacts(
    x_scaled: np.ndarray,
    pca_points: np.ndarray,
    labels: np.ndarray,
    centroids_pca: np.ndarray,
    output_dir: Path = REPORTS_DIR,
) -> Dict[str, object]:
    """Generate the core report artifacts for the weather module."""

    ensure_directories()
    output_dir.mkdir(parents=True, exist_ok=True)

    candidate_results = evaluate_kmeans_candidates(x_scaled, range(2, min(11, len(x_scaled))))
    elbow_path = plot_k_search_results(candidate_results, output_dir / "weather_k_search.png")
    pca_path = plot_cluster_pca(pca_points, labels, centroids_pca, output_dir / "weather_pca_clusters.png")

    best_result = max(candidate_results, key=lambda item: item["silhouette"]) if candidate_results else {}
    return {
        "k_search_path": str(elbow_path),
        "pca_clusters_path": str(pca_path),
        "best_k": int(best_result["k"]) if best_result else None,
        "best_silhouette": float(best_result["silhouette"]) if best_result else None,
    }
