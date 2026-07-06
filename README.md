# Customer Segmentation using K-Means Clustering

An end-to-end, production-grade machine learning project implementing customer segmentation using K-Means clustering. This project follows industry best practices for data science workflows, including modular code structure, robust preprocessing, hyperparameter optimization, comparative model benchmarking, and business analytics.

---

## 1. Project Overview & Problem Statement
In retail marketing, a "one-size-fits-all" campaign is highly inefficient. Different customers exhibit different purchasing powers and spending habits. 
**Objective**: Segment the mall's customer base into distinct, cohesive groups based on their purchasing behavior (`Annual Income` and `Spending Score`) to enable the marketing department to design targeted campaigns, optimize promotional spending, and increase overall Customer Lifetime Value (LTV).

---

## 2. Project Structure
The repository is organized following clean-code principles and separation of concerns:

```
CustomerSegmentation/
│
├── data/
│     └── Mall_Customers.csv      # Raw customer records
│
├── notebooks/
│     └── 01_EDA.ipynb            # Exploratory Data Analysis & visual profiling
│
├── src/
│     ├── preprocessing.py        # Data loading, cleaning, and StandardScaler
│     ├── clustering.py           # Model definitions (K-Means, Hierarchical, DBSCAN, GMM)
│     ├── evaluation.py           # Clustering evaluation metrics
│     └── visualization.py        # Cohesive plotting theme & visual helpers
│
├── outputs/
│     ├── elbow_curve.png         # Elbow Method visualization
│     ├── silhouette_plot.png     # Silhouette Score curve
│     ├── clustered_customers.png # Final 2D K-Means cluster scatter plot with centroids
│     ├── cluster_distribution.png# Distribution of customers per cluster
│     ├── pca_clusters_3d.png     # 3D clustering projected onto 2D using PCA
│     └── cluster_report.md       # Auto-generated business insights report
│
├── requirements.txt              # Project dependencies
├── main.py                       # Orchestrator execution script
└── README.md                     # Project documentation
```

### Why this structure is used in real-world ML:
- **Reproducibility**: Isolating raw data in `data/` prevents modifications.
- **Git Hygiene**: Jupyter Notebooks (`.ipynb`) save state and metadata, making code reviews difficult. Production code is kept in version-controlled `.py` files inside `src/`.
- **Modularity**: Code is broken down into small, reusable modules with high cohesion and low coupling, allowing components to be tested and deployed independently.

---

## 3. Dataset Description
- **Source**: `Mall_Customers.csv`
- **Size**: 200 records, 5 columns:
  - `CustomerID`: Unique identifier for each customer.
  - `Gender`: Categorical variable (`Male` / `Female`).
  - `Age`: Age of the customer (18 to 70 years).
  - `Annual Income (k$)`: Annual income of the customer in thousands of dollars ($15k to $137k).
  - `Spending Score (1-100)`: Score assigned by the mall based on customer behavior and spending nature (1 to 99).
- **Data Quality**: 0 missing values, 0 duplicate records.

---

## 4. Exploratory Data Analysis (EDA) Summary
- **Distributions**:
  - `Age` is slightly right-skewed, peaking around 30-35 years.
  - `Annual Income` is roughly normally distributed, peaking around $60k-$80k.
  - `Spending Score` shows a uniform-like distribution with a large peak around the 50 mark.
- **Gender Breakdown**: 56% Female, 44% Male.
- **Correlations**: Weak negative correlation between Age and Spending Score (-0.33), indicating younger customers tend to have slightly higher spending scores. Weak correlation between Annual Income and Spending Score (0.01).
- **Outliers**: A boxplot analysis shows only one minor outlier in `Annual Income` (around $137k), which does not significantly impact K-Means clustering.

---

## 5. Preprocessing & Feature Scaling
- **Feature Selection**: We select `Annual Income` and `Spending Score` as our primary clustering features to create highly interpretable customer segments.
- **Scaling**: We apply Z-score standardization (using `StandardScaler`):
  $$x_{\text{scaled}} = \frac{x - \mu}{\sigma}$$
  - **Why scaling is mandatory for K-Means**: K-Means relies on **Euclidean distance** to calculate similarities. If one feature has a much larger range (e.g., income in thousands) than another (e.g., spending score from 1-100), the larger feature will dominate the distance calculations. Scaling maps all features to the same scale ($\mu = 0, \sigma^2 = 1$).

---

## 6. Hyperparameter Optimization: Choosing K
Rather than assuming $K=5$, we run quantitative evaluations for $K \in [1, 10]$:
1. **Elbow Method (WCSS)**: Plotting WCSS (inertia) against $K$ reveals a clear "bend" or "elbow" at **K = 5**. Beyond this point, WCSS decreases much slower.
2. **Silhouette Score**: Average silhouette coefficients are computed for $K \in [2, 10]$. The score peaks at **K = 5** ($S = 0.5547$).

Both metrics converge to show that **K = 5** is the optimal partition for this dataset.

---

## 7. Model Evaluation Metrics
At $K=5$, the trained model achieves:
- **Inertia (WCSS)**: `65.57` (Tight clusters)
- **Silhouette Coefficient**: `0.5547` (Strong cluster structure)
- **Davies-Bouldin Index**: `0.5722` (Low index indicates excellent separation)
- **Calinski-Harabasz Score**: `248.65` (High value shows clear cluster separation)

---

## 8. Customer Profile & Business Insights
The 5 customer segments identified:

| Cluster | Profile Name | Average Age | Average Income | Average Spending | Strategy & Recommendations |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **0** | **Middle-of-the-Road** | 42.7 yrs | $55.3k | 49.5/100 | *Moderate Spend/Income*. Target with standard seasonal promotions and standard loyalty incentives. |
| **1** | **VIP / Target** | 32.7 yrs | $86.5k | 82.1/100 | *High Income, High Spending*. Core revenue drivers. Reward with high-tier VIP clubs, pre-access sales, and luxury concierge services. |
| **2** | **Impulsive Spendthrifts** | 25.3 yrs | $25.7k | 79.4/100 | *Low Income, High Spending*. Focus on younger shoppers. Target with Buy-Now-Pay-Later (BNPL) schemes, flash discounts, and viral social media campaigns. |
| **3** | **Careful Skeptics** | 41.1 yrs | $88.2k | 17.1/100 | *High Income, Low Spending*. High purchasing power but conservative. Engage with premium quality assurance, utility-focused products, and personalized customer care. |
| **4** | **Frugal Savers** | 45.2 yrs | $26.3k | 20.9/100 | *Low Income, Low Spending*. Highly price-sensitive. Promote value-packs, bundle discounts, clearance items, and budget-friendly product lines. |

---

## 9. Comparative Benchmarks (Bonus Experiments)
- **Scale Sensitivity**: Without scaling, the Silhouette Score drops, and centroids are pulled by the scale of Annual Income.
- **Initialization Efficiency**: K-Means++ converges in **4 iterations** (WCSS: 65.57), while Random Initialization takes **10 iterations** (WCSS: 65.57). This shows K-Means++ selects smarter seeds.
- **Stability**: Calculating the Adjusted Rand Index (ARI) between random seeds yields **ARI = 1.0000**, confirming that K-Means++ is highly stable and robust to the initial seed.
- **Alternative Algorithms**:
  - **Hierarchical Clustering (Ward)**: Silhouette = 0.5538 (comparable to K-Means, good hierarchical tree interpretation).
  - **GMM**: Silhouette = 0.5537 (soft probability assignment, captures overlapping distributions).
  - **DBSCAN**: Silhouette = 0.4368 (finds dense areas, automatically detects noise, but sensitive to the density parameter `eps`).

---

## 10. Installation & Usage

### Setup
1. Clone or download this repository.
2. Initialize virtual environment and activate it:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Execution
Run the full ML pipeline and generate reports/plots:
```bash
python3 main.py
```

To run the exploratory notebook:
```bash
jupyter notebook notebooks/01_EDA.ipynb
```
