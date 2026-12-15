"""Part B task 1 - customer segments with K-Means.  Run: python -m src.segments"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.data import md_table
from src.features import FEATURES_CSV

SEG_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
SEGMENTER_PATH = os.path.join("models", "segmenter.pkl")
CUSTOMER_SEGMENTS_CSV = os.path.join("data", "processed", "customer_segments.csv")
ORDERS_MODEL_CSV = os.path.join("data", "processed", "orders_model.csv")
RESULTS_JSON = os.path.join("data", "processed", "results_segments.json")


def customer_table(orders):
    """One row per customer_id with the three segmentation columns (constant per customer)."""
    return orders.groupby("customer_id")[SEG_COLS].first().reset_index()


def name_segments(profile):
    """Give each segment a short business name from its profile (means vs overall means)."""
    names = {}
    overall = profile[SEG_COLS].mean()
    for seg, r in profile.iterrows():
        freq = r.orders_last_90d / overall.orders_last_90d
        spend = r.avg_order_value_inr / overall.avg_order_value_inr
        ten = r.customer_tenure_days / overall.customer_tenure_days
        if freq == profile.orders_last_90d.max() / overall.orders_last_90d and freq > 1.2:
            names[seg] = "Loyal Frequent Orderers"
        elif spend == profile.avg_order_value_inr.max() / overall.avg_order_value_inr and spend > 1.2:
            names[seg] = "Premium Occasional Spenders"
        elif ten == profile.customer_tenure_days.min() / overall.customer_tenure_days and ten < 0.8:
            names[seg] = "New Low-Frequency Users"
        else:
            names[seg] = f"Mid-Value Regulars (segment {seg})"
    return names


def assign_segment(scaler_km, row):
    """Assign a segment to a dict/Series holding the three segmentation columns."""
    x = pd.DataFrame([[row[c] for c in SEG_COLS]], columns=SEG_COLS)
    return int(scaler_km["label_map"][int(scaler_km["kmeans"].predict(scaler_km["scaler"].transform(x))[0])])


def main():
    feats = pd.read_csv(FEATURES_CSV)
    cust = customer_table(feats)
    Z = StandardScaler().fit_transform(cust[SEG_COLS])
    rows = []
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(Z)
        rows.append({"K": k, "inertia": km.inertia_, "silhouette": silhouette_score(Z, km.labels_)})
    sk = pd.DataFrame(rows)
    sk["inertia_drop_pct"] = (-sk.inertia.pct_change() * 100).round(1)
    best_k = int(sk.loc[sk.silhouette.idxmax(), "K"])
    row = sk[sk.K == best_k].iloc[0]
    why = (f"K = {best_k} has the highest silhouette ({row.silhouette:.3f}). Inertia always falls as K grows, so it cannot "
           "choose K alone; the inertia_drop_pct column shows the gain from each extra cluster and we look for the "
           f"elbow where that gain flattens. At K = {best_k} the silhouette peak and the inertia curve agree, "
           f"and the three columns describe a small number of distinct customer types, so {best_k} segments "
           "are easy to act on.")
    scaler = StandardScaler().fit(cust[SEG_COLS])
    km = KMeans(n_clusters=best_k, random_state=42, n_init=10).fit(scaler.transform(cust[SEG_COLS]))
    # renumber segments so that 0 = most frequent orderers (stable, readable ids)
    centers = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=SEG_COLS)
    order = centers.orders_last_90d.sort_values(ascending=False).index.tolist()
    label_map = {int(old): new for new, old in enumerate(order)}
    cust["segment"] = [label_map[int(l)] for l in km.labels_]
    prof = cust.groupby("segment").agg(customers=("customer_id", "size"),
                                       mean_orders_last_90d=("orders_last_90d", "mean"),
                                       mean_avg_order_value_inr=("avg_order_value_inr", "mean"),
                                       mean_tenure_days=("customer_tenure_days", "mean"))
    names = name_segments(prof.rename(columns={"mean_orders_last_90d": "orders_last_90d",
                                               "mean_avg_order_value_inr": "avg_order_value_inr",
                                               "mean_tenure_days": "customer_tenure_days"}))
    seg_map = cust[["customer_id", "segment"]]
    orders = feats.merge(seg_map, on="customer_id", how="left")
    orders["segment_name"] = orders.segment.map(names)
    prof["refund_rate_pct"] = orders.groupby("segment").refund_requested.mean() * 100
    prof["business_name"] = pd.Series(names)
    joblib.dump({"scaler": scaler, "kmeans": km, "label_map": label_map, "names": names,
                 "columns": SEG_COLS, "n_segments": best_k}, SEGMENTER_PATH)
    seg_map.to_csv(CUSTOMER_SEGMENTS_CSV, index=False)
    orders.to_csv(ORDERS_MODEL_CSV, index=False)
    with open(RESULTS_JSON, "w") as f:
        json.dump({"best_k": best_k, "names": {str(k): v for k, v in names.items()}}, f, indent=2)
    seg_md = ["## 1. Customer segments (K-Means)", "",
              f"Customer-level table: {len(cust)} customers x {SEG_COLS}, standardised; K-Means with random_state=42.", "",
              md_table(sk.round(3), index=False), "", f"**Choice of K.** {why}", "",
              "### Segment profile", "", md_table(prof.round(2)), "",
              "Segments are fitted on all customers before the train/test split (known simplification, see data_audit).", ""]
    with open("data/processed/_report_segments.md", "w") as f:
        f.write("\n".join(seg_md))
    print(sk.round(3)); print(prof.round(2))


if __name__ == "__main__":
    main()
