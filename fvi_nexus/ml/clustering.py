"""
Ecological clustering — unsupervised structure discovery on environmental features.

Region profile `cluster_bias` perturbs the feature manifold and adjusts cluster cardinality
so each AO produces distinct PCA topology and K-Means partitions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


@dataclass
class ClusteringResult:
    labels: np.ndarray
    xy: np.ndarray
    explained_variance_ratio: np.ndarray
    n_clusters: int


def fit_ecological_clusters(
    features: np.ndarray,
    profile: Mapping[str, Any] | None = None,
    random_state: int = 42,
) -> ClusteringResult:
    """
    Standardize features, apply optional AO-specific manifold tilt, run KMeans, PCA-2 embed.
    """
    if profile is not None:
        rng = np.random.default_rng(random_state + int(float(profile.get("cluster_bias", 1.0)) * 1000) % 10_000)
    else:
        rng = np.random.default_rng(random_state)
    X = np.asarray(features, dtype=float)
    if profile is not None:
        bias = float(profile.get("cluster_bias", 1.0))
        tilt = (bias - 1.0) * 0.045
        noise = rng.normal(0, 0.012 * bias, size=X.shape)
        X = X * (1.0 + tilt) + noise

    n_clusters = int(np.clip(round(4.0 + (float(profile.get("cluster_bias", 1.0)) - 1.0) * 2.2), 3, 6)) if profile else 4

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=12)
    labels = km.fit_predict(Xs)
    pca = PCA(n_components=2, random_state=random_state)
    xy = pca.fit_transform(Xs)
    return ClusteringResult(
        labels=labels.astype(int),
        xy=xy.astype(float),
        explained_variance_ratio=pca.explained_variance_ratio_.astype(float),
        n_clusters=n_clusters,
    )
