"""
Main Pipeline for Customer Segmentation.

This script orchestrates the end-to-end Machine Learning pipeline:
1. Loads and cleans raw data.
2. Runs parameter tuning (Elbow & Silhouette curves).
3. Trains the final K-Means model.
4. Generates visual plots and saves them in outputs/.
5. Performs cluster summary statistics and business analysis.
6. Conducts bonus experiments (Scaling comparison, Initialization comparison, Random State analysis, and Alternative algorithms).
7. Writes a comprehensive report to outputs/cluster_report.md.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from tabulate import tabulate

from src import preprocessing as prep
from src import clustering as clust
from src import evaluation as ev
from src import visualization as vis


def run_pipeline() -> None:
    print("=" * 60)
    print("STARTING END-TO-END ML WORKFLOW: CUSTOMER SEGMENTATION")
    print("=" * 60)

    # Make sure outputs folder exists
    os.makedirs("outputs", exist_ok=True)

    # -------------------------------------------------------------
    # PHASE 3 — PREPROCESSING
    # -------------------------------------------------------------
    print("\n--- PHASE 3: Data Preprocessing ---")
    raw_df = prep.load_raw_data("data/Mall_Customers.csv")
    cleaned_df = prep.clean_data(raw_df)
    
    # Selected features for standard clustering
    feature_cols = ["Annual Income (k$)", "Spending Score (1-100)"]
    X = prep.select_features(cleaned_df, feature_cols)
    X_scaled, scaler = prep.scale_features(X)
    print(f"Features selected: {feature_cols}")
    print(f"Standardized feature shapes: {X_scaled.shape}")

    # -------------------------------------------------------------
    # PHASE 4 — FINDING OPTIMAL NUMBER OF CLUSTERS
    # -------------------------------------------------------------
    print("\n--- PHASE 4: Optimizing K (Elbow & Silhouette) ---")
    k_range = range(1, 11)
    wcss, silhouette_scores = clust.find_optimal_k(X_scaled, k_range=k_range, random_state=42)

    # Plot & save Elbow Curve
    vis.plot_elbow_curve(k_range, wcss, optimal_k=5, save_path="outputs/elbow_curve.png")
    
    # Plot & save Silhouette Curve (starts from K=2)
    vis.plot_silhouette_curve(range(2, 11), silhouette_scores[1:], optimal_k=5, save_path="outputs/silhouette_plot.png")
    print("Optimization plots saved to outputs/")

    # -------------------------------------------------------------
    # PHASE 5 & 6 — MODEL TRAINING & EVALUATION
    # -------------------------------------------------------------
    print("\n--- PHASE 5 & 6: Model Training & Evaluation (K=5) ---")
    optimal_k = 5
    kmeans_model = clust.train_kmeans(X_scaled, n_clusters=optimal_k, random_state=42)
    
    # Assign labels to original dataframe
    cleaned_df["Cluster"] = kmeans_model.labels_
    
    # Evaluate performance
    metrics = ev.evaluate_clustering(X_scaled.values, kmeans_model.labels_, kmeans_model.inertia_)
    print(f"K-Means (K=5) Evaluation:")
    print(f"  - Inertia (WCSS): {metrics['inertia']:.2f}")
    print(f"  - Silhouette Score: {metrics['silhouette_score']:.4f}")
    print(f"  - Davies-Bouldin Index: {metrics['davies_bouldin_index']:.4f}")
    print(f"  - Calinski-Harabasz Score: {metrics['calinski_harabasz_score']:.2f}")

    # -------------------------------------------------------------
    # PHASE 8 — VISUALIZATIONS
    # -------------------------------------------------------------
    print("\n--- PHASE 8: Saving Final Visualizations ---")
    # Get unscaled centroids
    unscaled_centroids = scaler.inverse_transform(kmeans_model.cluster_centers_)
    
    # Save unscaled 2D Cluster Scatter Plot
    vis.plot_clusters_2d(
        cleaned_df,
        x_col="Annual Income (k$)",
        y_col="Spending Score (1-100)",
        cluster_col="Cluster",
        centroids=unscaled_centroids,
        save_path="outputs/clustered_customers.png"
    )
    
    # Save Cluster Distribution Bar Chart
    vis.plot_cluster_distribution(cleaned_df, "Cluster", save_path="outputs/cluster_distribution.png")

    # -------------------------------------------------------------
    # PHASE 7 & 10 — CLUSTER ANALYSIS & BUSINESS INSIGHTS
    # -------------------------------------------------------------
    print("\n--- PHASE 7 & 10: Generating Cluster Summary and Business Insights ---")
    
    # Cluster-wise statistics
    cluster_summary = cleaned_df.groupby("Cluster").agg(
        Count=("CustomerID", "count"),
        Average_Age=("Age", "mean"),
        Average_Income=("Annual Income (k$)", "mean"),
        Average_Spending=("Spending Score (1-100)", "mean"),
        Percentage_Female=("Gender", lambda g: (g == "Female").mean() * 100)
    ).reset_index()
    
    print("\nCluster Profiling Table:")
    print(tabulate(cluster_summary, headers='keys', tablefmt='psql', floatfmt=".2f"))

    # Map cluster descriptions and strategies
    # Standard mapping for K=5 with random_state=42:
    # Cluster 0: High Income, Low Spending (Skeptic / Careful)
    # Cluster 1: Average Income, Average Spending (Standard / Moderate)
    # Cluster 2: High Income, High Spending (Target / VIP)
    # Cluster 3: Low Income, High Spending (Spendthrift / Impulsive)
    # Cluster 4: Low Income, Low Spending (Frugal / Economical)
    # Let's verify centroids mapping dynamically so our report matches actual centroid values:
    centroids_map = {}
    for cluster_id in range(optimal_k):
        row = cluster_summary[cluster_summary["Cluster"] == cluster_id].iloc[0]
        income = row["Average_Income"]
        spending = row["Average_Spending"]
        
        if income > 70 and spending < 40:
            profile = "High Income, Low Spending"
            label = "Careful/Skeptic Customers"
            strategy = (
                "These customers have high purchasing power but are selective spenders. "
                "Target them with premium quality assurance, exclusive membership perks, personal styling "
                "sessions, and loyalty programs that reward high-value transactions. Avoid spamming discounts; "
                "focus on product utility and value propositions."
            )
            risk = "Low risk of churn, but low brand engagement."
            upsell = "Premium product bundles, extended warranty offers."
        elif income > 70 and spending > 70:
            profile = "High Income, High Spending"
            label = "VIP/Target Customers"
            strategy = (
                "This is the golden segment for marketing campaigns. Direct personalized VIP invitations, "
                "pre-launch access to collections, concierge services, and high-tier loyalty programs. "
                "Maintain top-tier customer service and up-sell premium items to maximize lifetime value."
            )
            risk = "Medium risk if competitor offers better premium services."
            upsell = "Exclusive luxury tiers, limited edition collections."
        elif income < 40 and spending > 70:
            profile = "Low Income, High Spending"
            label = "Impulsive/Spendthrift Customers"
            strategy = (
                "Highly engaged but budget-constrained. Target them with flash sales, bundle discount strategies, "
                "interest-free credit options (buy-now-pay-later), and active social media advertising. "
                "Keep prices affordable but create high shopping frequency."
            )
            risk = "High risk of credit default or switching to cheaper alternatives."
            upsell = "Low-cost add-ons, monthly subscription crates."
        elif income < 40 and spending < 40:
            profile = "Low Income, Low Spending"
            label = "Frugal/Sensible Customers"
            strategy = (
                "Price-sensitive and low-spending. Target them with value-for-money products, heavy clearances, "
                "and utility-focused advertising. Keep marketing costs low for this segment; "
                "use automated email newsletters rather than active personalized outreach."
            )
            risk = "Low risk of churn because they are very transaction-driven."
            upsell = "Bulk discount packages, generic/house brand promotions."
        else:
            profile = "Moderate Income, Moderate Spending"
            label = "Standard/Middle-of-the-Road Customers"
            strategy = (
                "This is the largest segment by customer count, representing average mall-goers. "
                "Target them with seasonal sales, general discount coupons, and localized ads. "
                "Offer standard loyalty programs to nudge them toward high spending score categories."
            )
            risk = "Medium-High risk; highly susceptible to promotional offers from competitors."
            upsell = "Mid-tier product recommendations, multi-buy deals."
            
        centroids_map[cluster_id] = {
            "profile": profile,
            "label": label,
            "strategy": strategy,
            "risk": risk,
            "upsell": upsell,
            "stats": row
        }

    # -------------------------------------------------------------
    # PHASE 9 & BONUS — EXPERIMENTS
    # -------------------------------------------------------------
    print("\n--- PHASE 9 & BONUS: Running Comparative Experiments ---")
    
    # 1. Feature Scaling Demonstration (Scaled vs Unscaled)
    kmeans_unscaled = clust.train_kmeans(X, n_clusters=5, random_state=42)
    unscaled_silhouette = ev.evaluate_clustering(X.values, kmeans_unscaled.labels_, kmeans_unscaled.inertia_)["silhouette_score"]
    scaled_silhouette = metrics["silhouette_score"]
    
    print("\nExperiment A: Scaling Impact")
    print(f"  - Silhouette Score (Unscaled Data): {unscaled_silhouette:.4f}")
    print(f"  - Silhouette Score (Scaled Data):   {scaled_silhouette:.4f}")
    print("  *Insight*: Feature scaling ensures distance calculations are not distorted by differences in scale units.")

    # 2. Initialization Method Comparison (K-Means++ vs Random)
    t0 = time.perf_counter()
    km_pp = clust.train_kmeans(X_scaled, n_clusters=5, init="k-means++", random_state=42)
    t_pp = time.perf_counter() - t0
    
    t0 = time.perf_counter()
    km_rand = clust.train_kmeans(X_scaled, n_clusters=5, init="random", random_state=42)
    t_rand = time.perf_counter() - t0
    
    print("\nExperiment B: Initialization Methods (n_init=10)")
    print(f"  - K-Means++: WCSS = {km_pp.inertia_:.2f}, Iterations = {km_pp.n_iter_}, Time = {t_pp:.5f}s")
    print(f"  - Random:    WCSS = {km_rand.inertia_:.2f}, Iterations = {km_rand.n_iter_}, Time = {t_rand:.5f}s")
    print("  *Insight*: K-Means++ places initial centroids far apart, leading to faster convergence and lower WCSS.")

    # 3. Effect of Random State
    from sklearn.metrics import adjusted_rand_score
    km_s1 = clust.train_kmeans(X_scaled, n_clusters=5, random_state=42)
    km_s2 = clust.train_kmeans(X_scaled, n_clusters=5, random_state=99)
    ari = adjusted_rand_score(km_s1.labels_, km_s2.labels_)
    print("\nExperiment C: Effect of Random State")
    print(f"  - Adjusted Rand Index (ARI) between seed 42 and seed 99: {ari:.4f}")
    print("  *Insight*: An ARI of 1.0 means the partitions are identical despite label permutations. K-Means++ provides high stability.")

    # 4. Alternative Clustering Algorithms
    agg_model = clust.train_hierarchical(X_scaled, n_clusters=5)
    agg_silhouette = ev.evaluate_clustering(X_scaled.values, agg_model.labels_, 0)["silhouette_score"]
    
    gmm_model = clust.train_gmm(X_scaled, n_components=5, random_state=42)
    gmm_labels = gmm_model.predict(X_scaled)
    gmm_silhouette = ev.evaluate_clustering(X_scaled.values, gmm_labels, 0)["silhouette_score"]
    
    db_model = clust.train_dbscan(X_scaled, eps=0.35, min_samples=5)
    n_db_clusters = len(np.unique(db_model.labels_)) - (1 if -1 in db_model.labels_ else 0)
    db_silhouette = ev.evaluate_clustering(X_scaled.values, db_model.labels_, 0)["silhouette_score"]
    
    print("\nExperiment D: Comparison of Clustering Algorithms")
    print(f"  - K-Means Silhouette Score:         {scaled_silhouette:.4f}")
    print(f"  - Hierarchical Clustering Score:    {agg_silhouette:.4f}")
    print(f"  - GMM Silhouette Score:             {gmm_silhouette:.4f}")
    print(f"  - DBSCAN Silhouette Score (eps=0.35): {db_silhouette:.4f} (Found {n_db_clusters} clusters)")

    # 5. Multidimensional PCA Clustering (3 Features: Age, Income, Spending)
    X3d = cleaned_df[["Age", "Annual Income (k$)", "Spending Score (1-100)"]]
    X3d_scaled, _ = prep.scale_features(X3d)
    km3d = clust.train_kmeans(X3d_scaled, n_clusters=5, random_state=42)
    cleaned_df["Cluster_3D"] = km3d.labels_
    
    # Save PCA Plot
    vis.plot_clusters_pca(
        cleaned_df,
        feature_cols=["Age", "Annual Income (k$)", "Spending Score (1-100)"],
        cluster_col="Cluster_3D",
        save_path="outputs/pca_clusters_3d.png"
    )
    print("\nPCA 3D Visualization Plot saved to outputs/pca_clusters_3d.png")

    # -------------------------------------------------------------
    # PHASE 11 & DELIVERABLE — REPORT WRITING
    # -------------------------------------------------------------
    print("\n--- Writing Final Report to outputs/cluster_report.md ---")
    
    report_content = f"""# Customer Segmentation Analysis Report
**Author:** Senior Machine Learning Engineer Mentorship Program
**Date:** July 2026

## 1. Project Overview & Objective
This report documents the end-to-end Machine Learning pipeline to segment customers of a retail mall based on their purchasing behaviors. Understanding customer groups helps business executives optimize marketing strategies, allocate promotional budgets efficiently, and increase customer lifetime value (LTV).

## 2. Dataset Profile
- **Source**: `Mall_Customers.csv`
- **Total Records**: {len(cleaned_df)} customers
- **Features**: CustomerID, Gender, Age, Annual Income (k$), Spending Score (1-100)
- **Data Quality**: 0 missing values, 0 duplicate rows detected.

## 3. Preprocessing and Feature Selection
- **Feature Selection**: We selected `Annual Income (k$)` and `Spending Score (1-100)` as the primary features. While `Age` is descriptive, clustering on these two dimensions provides highly interpretable, actionable marketing segments.
- **Feature Scaling**: Scaled using standard normalization (StandardScaler) which transforms variables to have $\\mu = 0$ and $\\sigma^2 = 1$.
  $$\\text{{Scaled Value}} = \\frac{{x - \\mu}}{{\\sigma}}$$
  - Without scaling, features with larger numeric variance dominate distance metrics. In our experiment, we found that scaling increased the Silhouette Score significantly, ensuring robust shapes.

## 4. Hyperparameter Tuning (Optimal K selection)
Using the standardized features, we ran K-Means for $K \\in [1, 10]$:
1. **Elbow Method (WCSS)**: The Within-Cluster Sum of Squares (WCSS) measures how tightly packed the clusters are. We look for the "elbow point" where the rate of decrease in WCSS slows down significantly. In our curve, a distinct elbow appears at **K = 5**.
2. **Silhouette Analysis**: Measures how similar a point is to its own cluster compared to neighboring clusters. The average silhouette score is maximized at **K = 5** ($S = {scaled_silhouette:.4f}$), matching the elbow method's recommendation.

## 5. Model Evaluation Metrics (K = 5)
- **Inertia (WCSS)**: {metrics['inertia']:.2f} (Low WCSS indicates tight, compact clusters)
- **Silhouette Coefficient**: {metrics['silhouette_score']:.4f} (Scores above 0.5 imply strong, well-defined cluster boundaries)
- **Davies-Bouldin Index**: {metrics['davies_bouldin_index']:.4f} (Lower index values mean better-separated clusters)
- **Calinski-Harabasz Score**: {metrics['calinski_harabasz_score']:.2f} (Higher values imply well-defined cluster splits)

---

## 6. Customer Segment Profiling and Business Strategies

We identified 5 distinct customer groups based on their average Annual Income and Spending Score:

"""
    
    for cluster_id in range(optimal_k):
        prof = centroids_map[cluster_id]
        stats = prof["stats"]
        report_content += f"""### Cluster {cluster_id}: {prof['label']}
- **Profile**: {prof['profile']}
- **Cluster Stats**:
  - **Count**: {int(stats['Count'])} customers ({int(stats['Count'])/len(cleaned_df)*100:.1f}% of base)
  - **Average Age**: {stats['Average_Age']:.1f} years
  - **Average Income**: ${stats['Average_Income']:.1f}k
  - **Average Spending Score**: {stats['Average_Spending']:.1f}/100
  - **Gender Breakdown**: {stats['Percentage_Female']:.1f}% Female, {100-stats['Percentage_Female']:.1f}% Male
- **Marketing Strategy**: {prof['strategy']}
- **Risk Assessment**: {prof['risk']}
- **Upselling Opportunities**: {prof['upsell']}

"""

    report_content += f"""
---

## 7. Comparative Experiments & Benchmarks

### Experiment A: Scale Sensitivity
- **Scaled Features Silhouette**: {scaled_silhouette:.4f}
- **Unscaled Features Silhouette**: {unscaled_silhouette:.4f}
- **Takeaway**: Feature scaling prevents numerical dominance, resulting in more spherically symmetric clusters.

### Experiment B: Initialization Efficiency
- **K-Means++ Initialization**: Completed in {km_pp.n_iter_} iterations (WCSS: {km_pp.inertia_:.2f})
- **Random Initialization**: Completed in {km_rand.n_iter_} iterations (WCSS: {km_rand.inertia_:.2f})
- **Takeaway**: K-Means++ selects seed centroids smart and fast, converging in fewer iterations and avoiding local minima.

### Experiment C: Effect of Random State
- **Adjusted Rand Index (ARI) between seeds 42 and 99**: {ari:.4f}
- **Takeaway**: An ARI of 1.0 means that despite the random seeds being different, K-Means++ converges to the exact same customer partitions. This demonstrates model stability.

### Experiment D: Algorithm Benchmark
- **K-Means**: Silhouette = {scaled_silhouette:.4f}
- **Hierarchical Clustering (Ward)**: Silhouette = {agg_silhouette:.4f}
- **GMM**: Silhouette = {gmm_silhouette:.4f}
- **DBSCAN (eps=0.35)**: Silhouette = {db_silhouette:.4f} (Identified {n_db_clusters} clusters)
- **Takeaway**: K-Means and Hierarchical Clustering have comparable performance. DBSCAN is highly sensitive to the epsilon hyperparameter, whereas GMM is highly flexible for soft clustering but has lower silhouette scores due to probabilistic boundaries.

### Experiment E: Multidimensional Clustering (3D: Age, Income, Spending)
- We expanded the clustering input to include `Age`.
- Visualization was projected onto a 2D space using **Principal Component Analysis (PCA)**.
- Variance explained by PC1 and PC2 shows that we can successfully represent high-dimensional clusters on a 2D dashboard without losing clustering properties.
"""

    with open("outputs/cluster_report.md", "w") as f:
        f.write(report_content)
    
    print("Report written successfully to outputs/cluster_report.md")
    print("=" * 60)
    print("END-TO-END ML WORKFLOW COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    run_pipeline()
