"""
Clustering Evaluation Module.

This module computes key clustering evaluation metrics:
- Silhouette Score
- Davies-Bouldin Index
- Calinski-Harabasz Score
- Within-Cluster Sum of Squares (Inertia)
"""

from typing import Dict
import numpy as np
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score


def evaluate_clustering(X: np.ndarray, labels: np.ndarray, inertia: float) -> Dict[str, float]:
    """
    Calculate and return a dictionary of clustering performance metrics.

    Args:
        X: The dataset (scaled or unscaled) used for clustering.
        labels: Predicted cluster labels for each sample.
        inertia: The sum of squared distances of samples to their closest cluster center.

    Returns:
        Dict containing metric names and their calculated values.
    """
    # Silhouette score is only defined if we have between 2 and N-1 clusters
    n_unique_labels = len(np.unique(labels))
    if n_unique_labels < 2 or n_unique_labels >= len(X):
        silhouette = float('nan')
        db_index = float('nan')
        ch_index = float('nan')
    else:
        silhouette = silhouette_score(X, labels)
        db_index = davies_bouldin_score(X, labels)
        ch_index = calinski_harabasz_score(X, labels)

    return {
        "inertia": inertia,
        "silhouette_score": silhouette,
        "davies_bouldin_index": db_index,
        "calinski_harabasz_score": ch_index
    }
