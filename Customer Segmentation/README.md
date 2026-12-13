# 🧩 Customer Segmentation (K-Means)

Groups 8,950 credit-card customers by purchase, payment and cash-advance behaviour for targeted marketing.

Dataset: [Credit Card Dataset for Clustering (Kaggle)](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata) — 18 columns, ~6 months of activity. Missing: `MINIMUM_PAYMENTS` (313), `CREDIT_LIMIT` (1).

## Workflow
Inspect → fill missing values, drop `CUST_ID` → EDA (histograms, boxplots, correlation heatmap) → `StandardScaler` → elbow method (k = 1–19) → K-Means (`k-means++`, k=8, `random_state=42`) → profile clusters by feature means.

## Results
Eight clusters from 82 to ~2,600 customers (silhouette ≈ 0.21). Recognisable groups: very small **big-spender** segment (avg purchases > 16,000), **frequent buyers**, **high-balance low-spend** customers, **low-activity** customers.

## Limitations / Next Steps
Mean imputation is skewed by outliers (use median); apply log transform to skewed money columns; validate k with silhouette and Davies–Bouldin; wrap in a `Pipeline` and save the model to score new customers.

## Tools
Python · pandas · NumPy · scikit-learn (KMeans, StandardScaler) · Matplotlib · Seaborn
