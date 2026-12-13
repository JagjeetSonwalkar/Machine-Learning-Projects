# 🤖 Machine Learning Projects

Three supervised and unsupervised learning projects in Python, each with a documented workflow, honest results and limitations.

| Project | Task | Algorithms | Headline result |
|---|---|---|---|
| [customer-churn-prediction](customer-churn-prediction) | Binary classification | Random Forest in sklearn Pipeline | Test accuracy 78.4%, macro-F1 0.75 |
| [Loan Repayment Prediction](Loan%20Repayment%20Prediction) | Imbalanced classification | Decision Tree, Bagging, AdaBoost, Random Forest, Gradient Boosting | ~85% accuracy equals the majority baseline; recall on defaulters only ~2% |
| [Customer Segmentation](Customer%20Segmentation) | Clustering | K-Means (k=8) | Segments such as big spenders and high-balance/low-spend |

## Techniques
Data cleaning · EDA · imputation · scaling · one-hot / label encoding · `Pipeline` + `ColumnTransformer` · train/test split · `StratifiedKFold` · `GridSearchCV` · ensemble learning · elbow method · model persistence (`joblib`) · evaluation (accuracy, macro precision/recall/F1, confusion matrix)

## Tools
Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · joblib · Jupyter
