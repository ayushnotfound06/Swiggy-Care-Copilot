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
