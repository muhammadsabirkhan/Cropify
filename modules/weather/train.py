"""Training entrypoint for the weather clustering model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from modules.weather.evaluate import compare_dbscan, evaluate_weather_artifacts
from modules.weather.preprocess import (
    BUNDLE_PATH,
    DATA_PATH,
    FEATURE_COLUMNS,
    MODELS_DIR,
    REPORTS_DIR,
    build_cluster_profiles,
    clean_weather_data,
    ensure_directories,
    load_weather_data,
    save_weather_eda_plots,
)


def train_weather_model(data_path: Path = DATA_PATH) -> Dict[str, object]:
    """Train K-Means, compare DBSCAN, and persist the weather advisory bundle."""

    ensure_directories()
    print("[Weather] Loading dataset...")
    df = load_weather_data(data_path)
    df = clean_weather_data(df)
    print(f"[Weather] Rows loaded: {len(df)}")

    print("[Weather] Generating EDA plots...")
    eda_files = save_weather_eda_plots(df)
    print("[Weather] EDA outputs:")
    for path in eda_files:
        print(f"  - {path}")

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(df[FEATURE_COLUMNS])

    print("[Weather] Searching for the best K using silhouette score...")
    candidate_results = []
    for k in range(2, min(11, len(df))):
        model = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = model.fit_predict(x_scaled)
        silhouette = float(__import__("sklearn.metrics", fromlist=["silhouette_score"]).silhouette_score(x_scaled, labels))
        candidate_results.append({"k": k, "inertia": float(model.inertia_), "silhouette": silhouette})
        print(f"[Weather] k={k}: inertia={model.inertia_:.2f}, silhouette={silhouette:.4f}")

    best_candidate = max(candidate_results, key=lambda item: item["silhouette"])
    best_k = int(best_candidate["k"])
    print(f"[Weather] Selected k={best_k}")

    kmeans = KMeans(n_clusters=best_k, n_init=10, random_state=42)
    labels = kmeans.fit_predict(x_scaled)

    pca = PCA(n_components=2, random_state=42)
    pca_points = pca.fit_transform(x_scaled)
    centroids_pca = pca.transform(kmeans.cluster_centers_)

    cluster_profiles = build_cluster_profiles(scaler.inverse_transform(kmeans.cluster_centers_))
    dbscan_summary = compare_dbscan(x_scaled)
    print("[Weather] DBSCAN comparison:")
    print(json.dumps(dbscan_summary, indent=2))

    bundle = {
        "scaler": scaler,
        "kmeans": kmeans,
        "pca": pca,
        "feature_columns": FEATURE_COLUMNS,
        "labels": labels,
        "pca_points": pca_points,
        "centroids_pca": centroids_pca,
        "cluster_profiles": cluster_profiles,
        "candidate_results": candidate_results,
        "best_k": best_k,
        "dbscan_summary": dbscan_summary,
    }

    joblib.dump(bundle, BUNDLE_PATH)
    print(f"[Weather] Bundle saved to {BUNDLE_PATH}")

    evaluation_summary = evaluate_weather_artifacts(
        x_scaled=x_scaled,
        pca_points=pca_points,
        labels=labels,
        centroids_pca=centroids_pca,
        output_dir=REPORTS_DIR,
    )
    bundle["evaluation_summary"] = evaluation_summary

    report_path = REPORTS_DIR / "weather_cluster_report.json"
    report_path.write_text(json.dumps({
        "best_k": best_k,
        "dbscan_summary": dbscan_summary,
        "cluster_profiles": cluster_profiles,
        "evaluation_summary": evaluation_summary,
    }, indent=2), encoding="utf-8")
    print(f"[Weather] Report saved to {report_path}")
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the weather clustering model.")
    parser.add_argument("--data-path", type=Path, default=DATA_PATH)
    args = parser.parse_args()
    train_weather_model(args.data_path)


if __name__ == "__main__":
    main()
