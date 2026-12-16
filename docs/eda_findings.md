# EDA findings (Part A)

Computed on the 4000 unique raw orders (80 duplicates dropped; missing values left as they are, pandas ignores them in these statistics).

## (a) Five-number summaries

| column | min | Q1 | median | Q3 | max |
|---|---|---|---|---|---|
| order_value_inr | 95.00 | 245.00 | 311.00 | 429.00 | 8874.00 |
| delivery_distance_km | 0.40 | 2.40 | 3.70 | 5.40 | 14.00 |
| actual_delivery_min | 13.00 | 39.00 | 49.00 | 59.00 | 290.00 |
| restaurant_rating | 2.50 | 3.70 | 4.10 | 4.40 | 5.00 |

Skewness (pandas `skew()`):

| column | skewness |
|---|---|
| order_value_inr | 12.594 |
| delivery_distance_km | 1.065 |
| actual_delivery_min | 2.599 |
| restaurant_rating | -0.137 |

**Most skewed: `order_value_inr`** (skewness 12.59); a few very large baskets (injected INR 4,500-9,000 orders plus the premium customer group) stretch the right tail far beyond the median.

## (b) Outliers by the 1.5 x IQR rule

| column | lower fence | upper fence | below lower | above upper | total outliers |
|---|---|---|---|---|---|
| order_value_inr | -31.00 | 705.00 | 0 | 410 | 410 |
| delivery_distance_km | -2.10 | 9.90 | 0 | 105 | 105 |
| actual_delivery_min | 9.00 | 89.00 | 0 | 105 | 105 |
| restaurant_rating | 2.65 | 5.45 | 12 | 0 | 12 |

## (c) Correlation of each numeric column with `refund_requested` (sorted by |r|)

| column | pearson r |
|---|---|
| delay_min | 0.386 |
| actual_delivery_min | 0.332 |
| restaurant_rating | -0.123 |
| order_hour | 0.078 |
| items_count | 0.050 |
| avg_order_value_inr | 0.037 |
| orders_last_90d | -0.036 |
| customer_tenure_days | -0.018 |
| delivery_distance_km | 0.016 |
| promised_eta_min | 0.014 |
| customer_age | -0.007 |
| order_value_inr | 0.003 |

`delay_min` (actual - promised) is derived and added only here for reference.

## (d) Refund rate (% of orders with refund_requested = 1)

**By city_tier**

| city_tier | orders | refund_rate_pct |
|---|---|---|
| Metro | 3183 | 10.050 |
| Tier-2 | 817 | 13.100 |

**By payment_mode**

| payment_mode | orders | refund_rate_pct |
|---|---|---|
| Card | 743 | 10.770 |
| Cash on Delivery | 694 | 12.100 |
| UPI | 2157 | 10.060 |
| Wallet | 406 | 11.330 |

**By weather**

| weather | orders | refund_rate_pct |
|---|---|---|
| Clear | 3230 | 9.720 |
| Rain | 770 | 14.680 |

Overall refund rate: 10.675%.
