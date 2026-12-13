# 📉 Customer Churn Prediction

Predicts whether a telecom customer will leave, using a Random Forest inside a scikit-learn Pipeline, with a command-line tool to score new customers.

Dataset: [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

## Results
| Split | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|
| Train | 82.8% | 0.788 | 0.849 | 0.803 |
| Test | 78.4% | 0.739 | 0.785 | 0.750 |

A ~4.4-point train/test gap suggests mild overfitting. Next steps: tune `max_depth` / `min_samples_leaf`, report ROC-AUC and recall on churners, try class weights.

## Pipeline
1. Load and clean data → `data/cleaned_data/Customer_Churn.csv`
2. EDA: summaries, distributions, box plots, correlation heatmap
3. Preprocess: numeric → median impute + scale; categorical → most-frequent impute + one-hot
4. Train Random Forest in one `Pipeline`; save `models/model.pkl`
5. Evaluate → `reports/metrics.json`, `reports/confusion_matrix.png`
6. Predict: interactive CLI returns churn probability

## Structure
```
customer-churn-prediction/
├── src/  config.py · load_data.py · EDA.py · preprocessing.py · train.py · evaluate.py · predict.py
├── data/ raw/ · cleaned_data/
├── models/  reports/  notebooks/
└── requirements.txt
```

## Run
```bash
pip install -r requirements.txt
python src/train.py
python src/evaluate.py
python src/predict.py
```

## Tools
Python · pandas · NumPy · scikit-learn · joblib · Matplotlib · Seaborn
