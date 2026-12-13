# 💳 Loan Repayment Prediction (Ensemble Learning)

Predicts whether a borrower will **not fully repay** a loan (`not.fully.paid`), comparing Decision Tree, Bagging, AdaBoost, Random Forest and Gradient Boosting.

**Data:** 9,578 loans × 14 features (LendingClub-style), no missing values. Target is imbalanced: ~84% repaid / 16% not.

## Workflow
Load and check → label-encode `purpose` → EDA (FICO vs repayment, purpose counts, correlation heatmap) → 70/30 split (`random_state=101`) → models tuned with 5-fold `StratifiedKFold` (GridSearch on tree depth, Bagging 100 trees, AdaBoost, Random Forest 600 trees, Gradient Boosting lr 0.05).

## Results (test set, 2,874 rows)
| Model | Accuracy | Recall (not repaid) |
|---|---|---|
| Decision Tree (depth 2) | 84.6% | 0.00 |
| Random Forest | ~84.7% | 0.02 |
| AdaBoost + Random Forest | ~84.8% | 0.02 |
| Gradient Boosting | ~84.4% | 0.02 |

> **Key lesson:** predicting "repaid" for everyone scores 84.6%, so all models are no better than that baseline and almost never catch defaulters. Accuracy is the wrong metric here.

## Next Steps
`class_weight="balanced"`, SMOTE or threshold tuning; evaluate with recall, PR-AUC and F1; one-hot encode `purpose`; add feature-importance and cost-based analysis.

Files: `Loan_Repayment_Prediction.ipynb`, `Loan_Repayment_Prediction.pdf`, `data/loan_data.csv`

## Tools
Python · pandas · scikit-learn · Matplotlib · Seaborn
