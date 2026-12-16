# Modelling report (Part B)

scikit-learn 1.9.1, pandas 3.0.6, NumPy 2.5.4. All splits and models use random_state=42.

## 1. Customer segments (K-Means)

Customer-level table: 1048 customers x ['orders_last_90d', 'avg_order_value_inr', 'customer_tenure_days'], standardised; K-Means with random_state=42.

| K | inertia | silhouette | inertia_drop_pct |
|---|---|---|---|
| 2 | 1473.634 | 0.534 | nan |
| 3 | 465.906 | 0.700 | 68.400 |
| 4 | 362.448 | 0.582 | 22.200 |
| 5 | 305.233 | 0.578 | 15.800 |
| 6 | 260.350 | 0.492 | 14.700 |

**Choice of K.** K = 3 has the highest silhouette (0.700). Inertia always falls as K grows, so it cannot choose K alone; the inertia_drop_pct column shows the gain from each extra cluster and we look for the elbow where that gain flattens. At K = 3 the silhouette peak and the inertia curve agree, and the three columns describe a small number of distinct customer types, so 3 segments are easy to act on.

### Segment profile

| segment | customers | mean_orders_last_90d | mean_avg_order_value_inr | mean_tenure_days | refund_rate_pct | business_name |
|---|---|---|---|---|---|---|
| 0 | 412 | 14.000 | 278.580 | 704.570 | 9.900 | Loyal Frequent Orderers |
| 1 | 270 | 5.120 | 740.000 | 510.990 | 12.780 | Premium Occasional Spenders |
| 2 | 366 | 2.220 | 325.950 | 60.990 | 11.410 | New Low-Frequency Users |

Segments are fitted on all customers before the train/test split (known simplification, see data_audit).


## 2. Train/test split

80/20 split, stratified on refund_requested (overall refund rate 10.675%). Segment is one-hot encoded (3 columns); the model has 36 features.

| part | rows | no refund (0) | refund (1) | refund rate % |
|---|---|---|---|---|
| train | 3200 | 2858 | 342 | 10.688 |
| test | 800 | 715 | 85 | 10.625 |

## 3. Baselines and the right metric

A model that always predicts 'no refund' has test accuracy **0.8938**. Accuracy is a poor measure here because about nine in ten orders are not refunded, so a model that never flags anything scores ~89% while catching zero refunds. Precision, recall, F1 and ROC AUC look at the rare refund class directly.

Logistic regression on standardised features (scaler fitted on the training part only, inside a Pipeline). Test-set confusion matrix at threshold 0.5:

| column | pred 0 (no refund) | pred 1 (refund) |
|---|---|---|
| true 0 (no refund) | 713 | 2 |
| true 1 (refund) | 67 | 18 |

Precision 0.900, recall 0.212, F1 0.343, ROC AUC 0.790.

## 4. Ensembles and 5-fold stratified cross-validation

Test metrics at threshold 0.5; CV = mean and standard deviation of ROC AUC over 5 stratified folds of the training part.

| model | precision | recall | f1 | roc_auc | cv_auc_mean | cv_auc_std | train_auc |
|---|---|---|---|---|---|---|---|
| Logistic regression | 0.900 | 0.212 | 0.343 | 0.790 | 0.764 | 0.025 | 0.787 |
| Random forest | 0.941 | 0.188 | 0.314 | 0.738 | 0.743 | 0.020 | 1.000 |
| XGBoost | 0.826 | 0.224 | 0.352 | 0.761 | 0.747 | 0.017 | 0.945 |

Test confusion matrices at 0.5:

*Random forest*

| column | pred 0 (no refund) | pred 1 (refund) |
|---|---|---|
| true 0 (no refund) | 714 | 1 |
| true 1 (refund) | 69 | 16 |

*XGBoost*

| column | pred 0 (no refund) | pred 1 (refund) |
|---|---|---|
| true 0 (no refund) | 711 | 4 |
| true 1 (refund) | 66 | 19 |

**Overfitting check (training AUC minus cross-validated AUC):**

* Logistic regression: train ROC AUC 0.787 vs CV 0.764: gap 0.023 -> no meaningful overfitting.
* Random forest: train ROC AUC 1.000 vs CV 0.743: gap 0.257 -> clear overfitting.
* XGBoost: train ROC AUC 0.945 vs CV 0.747: gap 0.198 -> clear overfitting.

Random forest out-of-bag score (accuracy): 0.9044.

## 5. Hyperparameter tuning

Scoring metric: **average_precision** (area under the precision-recall curve). With only ~11% positives, ROC AUC is dominated by the many easy negatives, while average precision only rewards ranking the rare refunds near the top, which is what proactive checks need. Both searches use the same 5-fold stratified CV on the training part.

* **GridSearchCV (random forest)**: grid {'n_estimators': [200, 400], 'max_depth': [4, 6, 10], 'min_samples_leaf': [5, 10, 20]} = 18 combinations x 5 folds = 90 fits.
* **RandomizedSearchCV (XGBoost)**: n_iter = 20 candidates drawn from a space of 1728 combinations x 5 folds = 100 fits (a full grid would need 8640).

RF best_params_: `{'max_depth': 10, 'min_samples_leaf': 10, 'n_estimators': 200}`  (CV average_precision = 0.4019)

XGBoost best_params_: `{'subsample': 1.0, 'n_estimators': 400, 'min_child_weight': 3, 'max_depth': 2, 'learning_rate': 0.01, 'colsample_bytree': 0.6}`  (CV average_precision = 0.4098)

Test-set metrics of each tuned `best_estimator_` (threshold 0.5):

| model | cv average_precision | candidates evaluated | precision | recall | f1 | roc_auc |
|---|---|---|---|---|---|---|
| Random forest (grid) | 0.402 | 18 | 1.000 | 0.176 | 0.300 | 0.773 |
| XGBoost (randomized) | 0.410 | 20 | 1.000 | 0.200 | 0.333 | 0.796 |

**Champion: XGBoost (randomized)**, chosen by the higher cross-validated average_precision (not by test score).

## 6. Decision threshold with a cost

Cost model: each false positive INR 15, each false negative INR 120. **This table is computed on the test set and the cheapest threshold is chosen from it; the cost estimate is therefore slightly optimistic (a decision made on the test set, a stated limitation).** For calibrated probabilities the textbook optimum would be 15/(15+120) = 0.111, below the lowest grid value 0.2.

| threshold | TP | FP | FN | TN | precision | recall | f1 | total cost INR |
|---|---|---|---|---|---|---|---|---|
| 0.200 | 39 | 63 | 46 | 652 | 0.382 | 0.459 | 0.417 | 6465 |
| 0.300 | 25 | 15 | 60 | 700 | 0.625 | 0.294 | 0.400 | 7425 |
| 0.400 | 20 | 1 | 65 | 714 | 0.952 | 0.235 | 0.377 | 7815 |
| 0.500 | 17 | 0 | 68 | 715 | 1.000 | 0.200 | 0.333 | 8160 |

**Cheapest threshold: 0.2**, recorded as `RISK_THRESHOLD` in `src/predict.py`.

## 7. Regularisation and interpretation

Same standardised training data, C = 0.1 for both. L2 solver: `lbfgs`; L1 solver: `saga` (the default lbfgs cannot do L1).

| penalty | zero coefficients | non-zero |
|---|---|---|
| L2 | 0 | 36 |
| L1 | 24 | 12 |

Features removed by L1 (24): order_value_inr, delivery_distance_km, promised_eta_min, customer_age, customer_tenure_days, is_high_value_order, order_month, order_dayofweek, is_weekend, delay_ratio, value_per_item, membership_level_code, city_tier_Metro, city_tier_Tier-2, cuisine_category_North Indian, cuisine_category_South Indian, payment_mode_Card, payment_mode_Cash on Delivery, payment_mode_Wallet, weather_Clear, weather_Rain, segment_0, segment_1, segment_2.

Random forest (untuned baseline) out-of-bag score: **0.9044**. Ten most important features:

| feature | impurity importance | permutation importance (AUC drop, test) | perm. std |
|---|---|---|---|
| delay_ratio | 0.1068 | 0.0284 | 0.0156 |
| delay_min | 0.1012 | 0.0345 | 0.0184 |
| actual_delivery_min | 0.0916 | 0.0103 | 0.0068 |
| order_value_inr | 0.0568 | 0.0037 | 0.0079 |
| avg_order_value_inr | 0.0562 | -0.0011 | 0.0060 |
| value_per_item | 0.0561 | -0.0084 | 0.0079 |
| delivery_distance_km | 0.0553 | -0.0059 | 0.0105 |
| restaurant_rating | 0.0538 | 0.0193 | 0.0097 |
| customer_tenure_days | 0.0533 | -0.0023 | 0.0033 |
| promised_eta_min | 0.0468 | -0.0085 | 0.0081 |

Permutation importance is computed on the test set with `scoring='roc_auc'` (reporting only; nothing is chosen from it).

**Business sense.** delay_ratio, delay_min, actual_delivery_min, restaurant_rating fit the business story: lateness against the promise and poorly rated restaurants are what makes customers ask for refunds. order_value_inr, avg_order_value_inr, value_per_item, delivery_distance_km, customer_tenure_days, promised_eta_min have no causal story - impurity importance favours continuous columns with many split points, so a pure-noise column can rank high; the permutation column shows which of them really matter.

**No real signal (mean permutation importance not above its own standard deviation over 10 repeats):** order_value_inr, avg_order_value_inr, value_per_item, delivery_distance_km, customer_tenure_days, promised_eta_min.

## 8. Fairness check (city_tier, champion at RISK_THRESHOLD, test set)

| group | n | positives | actual refund rate | share predicted risky | recall | precision |
|---|---|---|---|---|---|---|
| Metro | 634 | 67 | 0.106 | 0.110 | 0.448 | 0.429 |
| Tier-2 | 166 | 18 | 0.108 | 0.193 | 0.500 | 0.281 |

| metric | absolute gap |
|---|---|
| share predicted risky | 0.082 |
| recall | 0.052 |
| precision | 0.147 |

* Demographic parity (share flagged): gap 0.082 -> acceptable (tolerance 0.10). The actual refund rates are similar (0.108 vs 0.106), so the gap is not explained by a base-rate difference in this test set and is driven by the model's higher scores for Tier-2 orders (they are delayed more).
* Equalized odds, recall: gap 0.052 -> acceptable; precision: gap 0.147 -> not clearly acceptable (tolerance 0.10).
* Mitigation to try if a gap is not acceptable: fit a separate threshold per city_tier (post-processing) so that recall is equalised, or re-weight Tier-2 training rows; then re-check cost.
* **Indicative only:** Tier-2 has 18 positive test orders, so these gaps carry wide uncertainty.

## 9. Versioning

See `models/model_registry.md`:

| version | file | training data | model type | key hyperparameters | test ROC AUC | test F1 (threshold 0.5) | date |
|---|---|---|---|---|---|---|---|
| v1 | models/model_v1.pkl | data/processed/orders_model.csv (train 80%, 3200 rows) | Logistic regression (untuned baseline, best baseline by CV ROC AUC) | {"C": 1.0, "scaler": "StandardScaler"} | 0.7901 | 0.3429 | 2026-12-16 |
| v2 | models/model_v2.pkl | data/processed/orders_model.csv (train 80%, 3200 rows) | XGBoost (randomized) tuned champion (selected by CV average_precision) | {"subsample": 1.0, "n_estimators": 400, "min_child_weight": 3, "max_depth": 2, "learning_rate": 0.01, "colsample_bytree": 0.6} | 0.7959 | 0.3333 | 2026-12-16 |

`src/predict.py` exposes `load_model('v1' | 'v2')`, `predict_one` and `predict_batch`.

