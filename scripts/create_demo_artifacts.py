"""Create demo model artifacts for Weather and Disease pages.

Creates:
- models/weather_cluster.pkl (joblib bundle)
- models/disease_model.h5 (tiny Keras model)
- models/disease_class_names.json

This is only for UI/demo purposes; replace with real trained artifacts later.
"""
from pathlib import Path
import json

root = Path(__file__).resolve().parents[1]
models_dir = root / "models"
models_dir.mkdir(parents=True, exist_ok=True)

# Create weather demo bundle
try:
    import joblib
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

    X = np.random.RandomState(42).rand(100, 4) * np.array([30.0, 100.0, 30.0, 300.0]) + np.array([10.0, 40.0, 2.0, 20.0])
    scaler = StandardScaler().fit(X)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10).fit(scaler.transform(X))
    pca = PCA(n_components=2, random_state=42).fit(scaler.transform(X))

    bundle = {
        'scaler': scaler,
        'kmeans': kmeans,
        'pca': pca,
        'feature_columns': ['temperature','humidity','wind_speed','rainfall'],
        'labels': kmeans.labels_,
        'pca_points': pca.transform(scaler.transform(X)),
        'centroids_pca': pca.transform(kmeans.cluster_centers_),
        'cluster_profiles': {
            i: {
                'name': f'Cluster {i}',
                'description': 'Demo cluster',
                'crops': ['Maize','Wheat'],
                'center': kmeans.cluster_centers_[i].tolist(),
            }
            for i in range(3)
        }
    }
    joblib.dump(bundle, models_dir / 'weather_cluster.pkl')
    print('Created weather demo bundle at', models_dir / 'weather_cluster.pkl')
except Exception as e:
    print('Weather demo creation failed:', e)

# Create tiny disease model
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models

    inp = layers.Input(shape=(128, 128, 3))
    x = layers.Rescaling(1.0 / 255.0)(inp)
    x = layers.Conv2D(8, 3, activation='relu')(x)
    x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    out = layers.Dense(2, activation='softmax')(x)
    model = models.Model(inp, out)

    model_path = models_dir / 'disease_model.h5'
    model.save(model_path)
    class_names = ['healthy', 'disease']
    (models_dir / 'disease_class_names.json').write_text(json.dumps(class_names), encoding='utf-8')
    print('Created tiny disease model at', model_path)
except Exception as e:
    print('Disease demo creation failed:', e)
