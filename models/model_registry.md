# Model registry

| version | file | training data | model type | key hyperparameters | test ROC AUC | test F1 (threshold 0.5) | date |
|---|---|---|---|---|---|---|---|
| v1 | models/model_v1.pkl | data/processed/orders_model.csv (train 80%, 3200 rows) | Logistic regression (untuned baseline, best baseline by CV ROC AUC) | {"C": 1.0, "scaler": "StandardScaler"} | 0.7901 | 0.3429 | 2026-12-16 |
| v2 | models/model_v2.pkl | data/processed/orders_model.csv (train 80%, 3200 rows) | XGBoost (randomized) tuned champion (selected by CV average_precision) | {"subsample": 1.0, "n_estimators": 400, "min_child_weight": 3, "max_depth": 2, "learning_rate": 0.01, "colsample_bytree": 0.6} | 0.7959 | 0.3333 | 2026-12-16 |

v2 is served with RISK_THRESHOLD = 0.2: F1 at that threshold = 0.4171, recall 0.4588, precision 0.3824.
