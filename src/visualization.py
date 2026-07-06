"""
Visualization Module for Customer Segmentation.

This module provides functions for plotting exploratory data analysis (EDA) charts
and clustering results with a professional, cohesive theme.
"""

from typing import List, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA

# Set professional plotting style
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 14,
    "axes.titlesize": 16,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "figure.titlesize": 18,
    "font.family": "sans-serif"
})

# Custom Harmonious Color Palette
PALETTE = ["#2b5c8f", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02", "#a6761d", "#666666"]
sns.set_palette(PALETTE)


def plot_distributions(df: pd.DataFrame, features: List[str], save_path: Optional[str] = None) -> None:
    """
    Plot the distribution (histogram + KDE) for a list of numerical features.

    Args:
        df: Input pandas DataFrame.
        features: List of column names to plot.
        save_path: Optional file path to save the generated figure.
    """
    n_features = len(features)
    fig, axes = plt.subplots(1, n_features, figsize=(6 * n_features, 5))
    
    if n_features == 1:
        axes = [axes]
        
    for i, col in enumerate(features):
        sns.histplot(df[col], kde=True, ax=axes[i], color=PALETTE[i % len(PALETTE)], bins=20)
        axes[i].set_title(f"Distribution of {col}", fontsize=14, pad=15)
        axes[i].set_xlabel(col, fontsize=12)
        axes[i].set_ylabel("Count / Density", fontsize=12)
        
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def plot_gender_distribution(df: pd.DataFrame, gender_col: str, save_path: Optional[str] = None) -> None:
    """
    Plot the count distribution and percentage breakdown of Gender.

    Args:
        df: Input pandas DataFrame.
        gender_col: Name of the gender column.
        save_path: Optional file path to save the generated figure.
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    
    counts = df[gender_col].value_counts()
    percentages = df[gender_col].value_counts(normalize=True) * 100
    
    sns.barplot(x=counts.index, y=counts.values, ax=ax, palette=[PALETTE[0], PALETTE[3]])
    
    for i, (count, pct) in enumerate(zip(counts, percentages)):
        ax.text(i, count + 2, f"{count} ({pct:.1f}%)", ha="center", fontsize=12, fontweight="bold")
        
    ax.set_title("Gender Distribution", fontsize=16, pad=15)
    ax.set_xlabel("Gender", fontsize=14)
    ax.set_ylabel("Count", fontsize=14)
    ax.set_ylim(0, max(counts.values) * 1.15)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def plot_correlation_heatmap(df: pd.DataFrame, numerical_features: List[str], save_path: Optional[str] = None) -> None:
    """
    Plot a correlation heatmap for numerical features.

    Args:
        df: Input pandas DataFrame.
        numerical_features: List of numerical column names.
        save_path: Optional file path to save the generated figure.
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    corr_matrix = df[numerical_features].corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=1,
        square=True,
        cbar_kws={"shrink": 0.8},
        ax=ax
    )
    
    ax.set_title("Correlation Heatmap", fontsize=16, pad=20)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def plot_pairplot(df: pd.DataFrame, features: List[str], hue_col: Optional[str] = None, save_path: Optional[str] = None) -> None:
    """
    Plot pair plots for the selected features.

    Args:
        df: Input pandas DataFrame.
        features: Columns to include in pair plot.
        hue_col: Column name to map to colors (e.g. 'Gender').
        save_path: Optional file path to save the generated figure.
    """
    g = sns.pairplot(df[features + ([hue_col] if hue_col else [])], hue=hue_col, palette=PALETTE[:2] if hue_col else None, height=2.5)
    g.fig.suptitle("Pair Plot of Features", y=1.02, fontsize=16)
    
    if save_path:
        g.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def plot_boxplots(df: pd.DataFrame, features: List[str], save_path: Optional[str] = None) -> None:
    """
    Plot boxplots of features to detect outliers.

    Args:
        df: Input pandas DataFrame.
        features: Columns to plot boxplots for.
        save_path: Optional file path to save the generated figure.
    """
    n_features = len(features)
    fig, axes = plt.subplots(1, n_features, figsize=(5 * n_features, 5))
    
    if n_features == 1:
        axes = [axes]
        
    for i, col in enumerate(features):
        sns.boxplot(y=df[col], ax=axes[i], color=PALETTE[(i + 2) % len(PALETTE)])
        axes[i].set_title(f"Boxplot of {col}", fontsize=14)
        axes[i].set_ylabel(col, fontsize=12)
        
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


# =========================================================================
# CLUSTERING VISUALIZATIONS
# =========================================================================

def plot_elbow_curve(k_range: range, wcss: List[float], optimal_k: Optional[int] = None, save_path: Optional[str] = None) -> None:
    """
    Plot the Elbow Curve showing WCSS (Inertia) for different K values.

    Args:
        k_range: The range of K values evaluated.
        wcss: Within-cluster sum of squares for each K.
        optimal_k: The selected optimal number of clusters to highlight.
        save_path: Optional file path to save the generated figure.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    
    ax.plot(k_range, wcss, marker='o', linestyle='-', color=PALETTE[0], linewidth=2.5, markersize=8, label="WCSS")
    
    if optimal_k is not None:
        idx = list(k_range).index(optimal_k)
        ax.scatter(optimal_k, wcss[idx], color='red', s=150, zorder=5, marker='*', label=f"Optimal K = {optimal_k}")
        ax.annotate(
            f"Elbow Point (K={optimal_k})",
            xy=(optimal_k, wcss[idx]),
            xytext=(optimal_k + 0.5, wcss[idx] + max(wcss) * 0.05),
            arrowprops=dict(facecolor='black', shrink=0.08, width=1, headwidth=6),
            fontsize=12,
            fontweight='bold'
        )
        
    ax.set_title("Elbow Method for Optimal K", fontsize=16, pad=15)
    ax.set_xlabel("Number of Clusters (K)", fontsize=14)
    ax.set_ylabel("Within-Cluster Sum of Squares (WCSS)", fontsize=14)
    ax.set_xticks(list(k_range))
    ax.grid(True, linestyle="--", alpha=0.7)
    ax.legend(fontsize=12)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def plot_silhouette_curve(k_range: range, silhouette_scores: List[float], optimal_k: Optional[int] = None, save_path: Optional[str] = None) -> None:
    """
    Plot the Silhouette Score Curve for different K values.

    Args:
        k_range: The range of K values evaluated (usually starting from 2).
        silhouette_scores: Silhouette scores for each K.
        optimal_k: The selected optimal number of clusters to highlight.
        save_path: Optional file path to save the generated figure.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    
    ax.plot(k_range, silhouette_scores, marker='s', linestyle='--', color=PALETTE[1], linewidth=2.5, markersize=8, label="Silhouette Score")
    
    if optimal_k is not None:
        idx = list(k_range).index(optimal_k)
        ax.scatter(optimal_k, silhouette_scores[idx], color='red', s=150, zorder=5, marker='*', label=f"Optimal K = {optimal_k}")
        ax.annotate(
            f"Max Score (K={optimal_k})",
            xy=(optimal_k, silhouette_scores[idx]),
            xytext=(optimal_k + 0.5, silhouette_scores[idx] - 0.05),
            arrowprops=dict(facecolor='black', shrink=0.08, width=1, headwidth=6),
            fontsize=12,
            fontweight='bold'
        )
        
    ax.set_title("Silhouette Scores for Different K", fontsize=16, pad=15)
    ax.set_xlabel("Number of Clusters (K)", fontsize=14)
    ax.set_ylabel("Average Silhouette Coefficient", fontsize=14)
    ax.set_xticks(list(k_range))
    ax.grid(True, linestyle="--", alpha=0.7)
    ax.legend(fontsize=12)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def plot_clusters_2d(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    cluster_col: str,
    centroids: Optional[np.ndarray] = None,
    save_path: Optional[str] = None
) -> None:
    """
    Plot 2D clusters with optional centroids.

    Args:
        df: Input DataFrame containing features and cluster labels.
        x_col: Column name for X-axis.
        y_col: Column name for Y-axis.
        cluster_col: Column name for cluster labels.
        centroids: Optional NumPy array of unscaled cluster centers (shape: K x 2).
        save_path: Optional file path to save the generated figure.
    """
    fig, ax = plt.subplots(figsize=(10, 7))
    
    # Sort clusters to have consistent legends
    unique_clusters = sorted(df[cluster_col].unique())
    
    for cluster in unique_clusters:
        cluster_data = df[df[cluster_col] == cluster]
        ax.scatter(
            cluster_data[x_col],
            cluster_data[y_col],
            label=f"Cluster {cluster}",
            s=70,
            alpha=0.8,
            edgecolors='w',
            linewidth=0.5,
            color=PALETTE[cluster % len(PALETTE)]
        )
        
    if centroids is not None:
        ax.scatter(
            centroids[:, 0],
            centroids[:, 1],
            s=350,
            marker='X',
            color='black',
            edgecolors='white',
            linewidths=2.5,
            label='Centroids',
            zorder=10
        )
        
    ax.set_title("Customer Segments (Income vs. Spending Score)", fontsize=18, pad=15)
    ax.set_xlabel(x_col, fontsize=14)
    ax.set_ylabel(y_col, fontsize=14)
    ax.legend(fontsize=12, frameon=True, facecolor='white', edgecolor='lightgray')
    ax.grid(True, linestyle="--", alpha=0.5)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def plot_cluster_distribution(df: pd.DataFrame, cluster_col: str, save_path: Optional[str] = None) -> None:
    """
    Plot the distribution of customers across the different clusters.

    Args:
        df: Input DataFrame containing the cluster column.
        cluster_col: Column name containing the cluster labels.
        save_path: Optional file path to save the generated figure.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    
    counts = df[cluster_col].value_counts().sort_index()
    percentages = df[cluster_col].value_counts(normalize=True).sort_index() * 100
    
    sns.barplot(x=counts.index, y=counts.values, ax=ax, palette=PALETTE[:len(counts)])
    
    for i, (count, pct) in enumerate(zip(counts, percentages)):
        ax.text(i, count + 1, f"{count}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=11, fontweight="bold")
        
    ax.set_title("Customer Distribution per Cluster", fontsize=16, pad=15)
    ax.set_xlabel("Cluster", fontsize=14)
    ax.set_ylabel("Number of Customers", fontsize=14)
    ax.set_ylim(0, max(counts.values) * 1.15)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def plot_clusters_pca(
    df: pd.DataFrame,
    feature_cols: List[str],
    cluster_col: str,
    save_path: Optional[str] = None
) -> None:
    """
    Reduce features using PCA to 2 components and plot clusters.
    Used for multidimensional clustering visualization (e.g. including Age, Income, Spending).

    Args:
        df: Input DataFrame containing feature columns and the cluster column.
        feature_cols: List of features to include in PCA.
        cluster_col: Column name containing cluster labels.
        save_path: Optional file path to save the generated figure.
    """
    # Exclude non-numeric fields if present
    X = df[feature_cols]
    
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X)
    
    pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
    pca_df["Cluster"] = df[cluster_col].values
    
    # Calculate variance explained
    var_explained = pca.explained_variance_ratio_ * 100
    
    fig, ax = plt.subplots(figsize=(10, 7))
    unique_clusters = sorted(pca_df["Cluster"].unique())
    
    for cluster in unique_clusters:
        cluster_data = pca_df[pca_df["Cluster"] == cluster]
        ax.scatter(
            cluster_data["PC1"],
            cluster_data["PC2"],
            label=f"Cluster {cluster}",
            s=70,
            alpha=0.8,
            edgecolors='w',
            linewidth=0.5,
            color=PALETTE[cluster % len(PALETTE)]
        )
        
    ax.set_title("Cluster Visualization in PCA-reduced Space", fontsize=18, pad=15)
    ax.set_xlabel(f"Principal Component 1 ({var_explained[0]:.1f}% var)", fontsize=14)
    ax.set_ylabel(f"Principal Component 2 ({var_explained[1]:.1f}% var)", fontsize=14)
    ax.legend(fontsize=12, frameon=True)
    ax.grid(True, linestyle="--", alpha=0.5)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
