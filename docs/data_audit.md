# Data audit (Part A)

Python 3.12.10, NumPy 2.5.4, pandas 3.0.6.

## 1. Raw orders (`data/raw/orders.csv`)

* Raw shape: **4080 rows x 21 columns**
* Fully duplicated rows: **80** (so 4000 unique orders, 1048 distinct customers)
* Missing cells (raw file): restaurant_rating = 169, customer_age = 195; after de-duplication 165 and 189.
* Refund rate on unique orders: 10.675% (427 of 4000).

### Data type and missing values per column

| column | dtype | missing |
|---|---|---|
| order_id | str | 0 |
| customer_id | str | 0 |
| order_date | str | 0 |
| order_hour | int64 | 0 |
| city | str | 0 |
| city_tier | str | 0 |
| cuisine_category | str | 0 |
| membership_level | str | 0 |
| payment_mode | str | 0 |
| weather | str | 0 |
| items_count | int64 | 0 |
| order_value_inr | int64 | 0 |
| delivery_distance_km | float64 | 0 |
| promised_eta_min | int64 | 0 |
| actual_delivery_min | int64 | 0 |
| restaurant_rating | float64 | 169 |
| customer_age | float64 | 195 |
| customer_tenure_days | int64 | 0 |
| orders_last_90d | int64 | 0 |
| avg_order_value_inr | int64 | 0 |
| refund_requested | int64 | 0 |

### `df.describe()` (numeric columns, raw file)

| column | count | mean | std | min | 25% | 50% | 75% | max |
|---|---|---|---|---|---|---|---|---|
| order_hour | 4080.000 | 17.283 | 3.780 | 10.000 | 14.000 | 18.000 | 20.000 | 23.000 |
| items_count | 4080.000 | 3.589 | 1.584 | 1.000 | 2.000 | 3.000 | 5.000 | 9.000 |
| order_value_inr | 4080.000 | 397.344 | 370.400 | 95.000 | 244.750 | 312.000 | 430.000 | 8874.000 |
| delivery_distance_km | 4080.000 | 4.132 | 2.369 | 0.400 | 2.400 | 3.700 | 5.400 | 14.000 |
| promised_eta_min | 4080.000 | 36.512 | 9.917 | 15.000 | 29.000 | 35.000 | 42.000 | 80.000 |
| actual_delivery_min | 4080.000 | 50.958 | 18.840 | 13.000 | 39.000 | 49.000 | 59.000 | 290.000 |
| restaurant_rating | 3911.000 | 4.084 | 0.492 | 2.500 | 3.700 | 4.100 | 4.400 | 5.000 |
| customer_age | 3885.000 | 40.798 | 13.889 | 18.000 | 28.000 | 41.000 | 53.000 | 65.000 |
| customer_tenure_days | 4080.000 | 557.574 | 293.422 | 3.000 | 417.750 | 588.000 | 755.000 | 1309.000 |
| orders_last_90d | 4080.000 | 10.913 | 5.775 | 1.000 | 5.000 | 13.000 | 15.000 | 22.000 |
| avg_order_value_inr | 4080.000 | 370.720 | 184.174 | 156.000 | 262.000 | 298.500 | 355.000 | 963.000 |
| refund_requested | 4080.000 | 0.107 | 0.309 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |

## 2. Cleaning choices

* **Duplicates.** The 80 exact duplicate rows are removed, keeping the first occurrence; a repeated row would count the same order twice and could leak between train and test.
* **order_date.** Parsed with the explicit format `%d-%m-%Y` (DD-MM-YYYY); an implicit parse would silently read 05-03-2026 as 3 May.
* **restaurant_rating (missing) -> median = 4.1.** Ratings are bounded (2.5-5.0), rounded to one decimal and slightly left-skewed, so the median is robust and always a plausible rating; the mean could give a value that is not on the 0.1 grid.
* **customer_age (missing) -> median = 41.0.** Ages are roughly uniform 18-65 with ~5% missing; the median keeps the age an integer inside the observed range and is not pulled by any extremes. Both medians are computed on all rows (known simplification, see section 4).
* **High-value orders are flagged, not deleted.** `is_high_value_order` is True when order_value_inr is outside [-31.0, 705.0] (IQR rule); **410** orders are flagged. Only 8 values are the injected extremes (INR 4,500-9,000); the rest are ordinary large baskets from the premium customer group (avg order value about INR 750). Deleting them would throw away real behaviour of exactly the customers whose refunds are costly, and the target is not affected by the order value in the generator, so a flag keeps the information and lets the model decide.

Result of `clean_orders`: 4000 rows, 0 missing cells, 0 duplicate order_id, order_date dtype `datetime64[us]`.

## 3. Feature engineering choices (`src/features.py`)

* **distance_band edges** (right-closed, lowest included): `[0, 2, 4, 6, 9, inf]` with labels `0-2`, `2-4`, `4-6`, `6-9`, `9+`. The observed range is 0.4-14.0 km, so every row lands in a band (and any future distance does too because the last edge is infinity).
* **membership_level_code** uses the explicit map Basic=0, Silver=1, Gold=2. An alphabetical integer encoding would give Basic=0, Gold=1, Silver=2, which puts Gold *below* Silver. Distance-based and linear models would then read Silver as 'more' than Gold, destroying the real Basic < Silver < Gold order.
* **No scaling in `build_features`.** Scaling statistics (mean, std) must come from the training part only; if they were computed here on all rows, test-set information would leak into the training pipeline. Scaling is therefore done inside a scikit-learn Pipeline in Part B, fitted on the training split.
* One-hot columns use fixed category lists, so a single new order produces exactly the same columns as the full table.

## 4. Known simplification

The cleaning statistics here (medians, IQR fences) and the customer segmentation in Part B are computed on **all rows**, before the train/test split. This is a small, deliberate simplification: the medians and fences barely move with the split, but strictly they should be learnt on the training part only.
