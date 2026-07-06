"""
Clustering Module.

This module provides functions to train K-Means clustering, find the optimal number
of clusters using Elbow and Silhouette metrics, and train alternative clustering models
(Hierarchical, DBSCAN, and GMM) for comparison.
"""

from typing import Tuple, List, Dict, Any
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score


def find_optimal_k(
    X: pd.DataFrame,
    k_range: range = range(1, 11),
    init: str = "k-means++",
    n_init: int = 10,
    random_state: int = 42
) -> Tuple[List[float], List[float]]:
    """
    Compute WCSS and Silhouette Scores for a range of cluster counts (K).

    Args:
        X: The scaled features.
        k_range: The range of K values to test.
        init: Initialization method ('k-means++' or 'random').
        n_init: Number of initializations.
        random_state: Seed for reproducibility.

    Returns:
        A tuple of (wcss_list, silhouette_list). Note that the silhouette_list will
        have its first element as NaN (for K=1, since silhouette is undefined).
    """
    wcss = []
    silhouette_scores = []

    for k in k_range:
        # Train KMeans
        kmeans = KMeans(n_clusters=k, init=init, n_init=n_init, random_state=random_state)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)

        # Calculate Silhouette Score (only valid for k >= 2)
        if k >= 2:
            score = silhouette_score(X, kmeans.labels_)
            silhouette_scores.append(score)
        else:
            silhouette_scores.append(float('nan'))

    return wcss, silhouette_scores


def train_kmeans(
    X: pd.DataFrame,
    n_clusters: int,
    init: str = "k-means++",
    n_init: int = 10,
    random_state: int = 42
) -> KMeans:
    """
    Train a K-Means model on the given dataset.

    Args:
        X: Feature dataset.
        n_clusters: Target number of clusters (K).
        init: Centroid initialization method ('k-means++' or 'random').
        n_init: Number of initializations.
        random_state: Seed for reproducibility.

    Returns:
        A fitted KMeans model instance.
    """
    kmeans = KMeans(n_clusters=n_clusters, init=init, n_init=n_init, random_state=random_state)
    kmeans.fit(X)
    return kmeans


def train_hierarchical(
    X: pd.DataFrame,
    n_clusters: int,
    affinity: str = "euclidean",
    linkage: str = "ward"
) -> AgglomerativeClustering:
    """
    Train Agglomerative Hierarchical Clustering.

    Args:
        X: Feature dataset.
        n_clusters: Target number of clusters.
        affinity: Distance metric ('euclidean', 'l1', 'l2', 'manhattan', 'cosine').
        linkage: Linkage criterion ('ward', 'complete', 'average', 'single').

    Returns:
        A fitted AgglomerativeClustering model instance.
    """
    # Note: in scikit-learn >= 1.2, AgglomerativeClustering uses metric instead of affinity
    try:
        model = AgglomerativeClustering(n_clusters=n_clusters, metric=affinity, linkage=linkage)
    except TypeError:
        # Fallback for older scikit-learn versions
        model = AgglomerativeClustering(n_clusters=n_clusters, affinity=affinity, linkage=linkage)
    model.fit(X)
    return model


def train_dbscan(
    X: pd.DataFrame,
    eps: float = 0.5,
    min_samples: int = 5,
    metric: str = "euclidean"
) -> DBSCAN:
    """
    Train DBSCAN Density-Based Clustering.

    Args:
        X: Feature dataset.
        eps: The maximum distance between two samples for one to be considered as in the neighborhood of the other.
        min_samples: The number of samples in a neighborhood for a point to be considered as a core point.
        metric: Distance metric to use.

    Returns:
        A fitted DBSCAN model instance.
    """
    model = DBSCAN(eps=eps, min_samples=min_samples, metric=metric)
    model.fit(X)
    return model


def train_gmm(
    X: pd.DataFrame,
    n_components: int,
    covariance_type: str = "full",
    random_state: int = 42
) -> GaussianMixture:
    """
    Train a Gaussian Mixture Model (GMM).

    Args:
        X: Feature dataset.
        n_components: Number of mixture components (clusters).
        covariance_type: Type of covariance parameters ('full', 'tied', 'diag', 'spherical').
        random_state: Seed for reproducibility.

    Returns:
        A fitted GaussianMixture model instance.
    """
    model = GaussianMixture(n_components=n_components, covariance_type=covariance_type, random_state=random_state)
    model.fit(X)
    return model
