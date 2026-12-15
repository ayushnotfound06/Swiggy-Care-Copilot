"""Part A - feature engineering (no scaling here; scaling happens inside modelling pipelines)."""
import os

import numpy as np
import pandas as pd

FEATURES_CSV = os.path.join("data", "processed", "orders_features.csv")

DISTANCE_EDGES = [0, 2, 4, 6, 9, np.inf]
DISTANCE_LABELS = ["0-2", "2-4", "4-6", "6-9", "9+"]
MEMBERSHIP_MAP = {"Basic": 0, "Silver": 1, "Gold": 2}
ONEHOT_LEVELS = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": ["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"],
    "payment_mode": ["UPI", "Card", "Cash on Delivery", "Wallet"],
    "weather": ["Clear", "Rain"],
}
SEGMENT_PREFIX = "segment_"

NUMERIC_MODEL_COLUMNS = [
    "order_hour", "items_count", "order_value_inr", "delivery_distance_km", "promised_eta_min",
    "actual_delivery_min", "restaurant_rating", "customer_age", "customer_tenure_days",
    "orders_last_90d", "avg_order_value_inr", "is_high_value_order", "order_month",
    "order_dayofweek", "is_weekend", "delay_min", "delay_ratio", "value_per_item",
    "membership_level_code",
]


def onehot_columns():
    return [f"{c}_{v}" for c, levels in ONEHOT_LEVELS.items() for v in levels]


def build_features(df):
    """Return a new DataFrame with date, derived, binned, ordinal and one-hot features.

    Keeps order_id, customer_id and refund_requested (when present). No scaling.
    """
    out = df.copy()
    out["order_date"] = pd.to_datetime(out["order_date"])
    out["order_month"] = out["order_date"].dt.month
    out["order_dayofweek"] = out["order_date"].dt.dayofweek
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)
    out["delay_min"] = out["actual_delivery_min"] - out["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / out["promised_eta_min"]
    out["value_per_item"] = out["order_value_inr"] / out["items_count"]
    out["distance_band"] = pd.cut(out["delivery_distance_km"], bins=DISTANCE_EDGES,
                                  labels=DISTANCE_LABELS, include_lowest=True).astype(str)
    out["membership_level_code"] = out["membership_level"].map(MEMBERSHIP_MAP)
    if "is_high_value_order" in out:
        out["is_high_value_order"] = out["is_high_value_order"].astype(int)
    for col, levels in ONEHOT_LEVELS.items():
        for v in levels:
            out[f"{col}_{v}"] = (out[col] == v).astype(int)
    return out


def to_model_matrix(feat, n_segments):
    """Select model columns from a feature table that has an integer `segment` column,
    one-hot encode the segment with a fixed number of columns, and return X (DataFrame)."""
    X = feat[NUMERIC_MODEL_COLUMNS + onehot_columns()].copy()
    for k in range(n_segments):
        X[f"{SEGMENT_PREFIX}{k}"] = (feat["segment"].to_numpy() == k).astype(int)
    return X.astype(float)


if __name__ == "__main__":
    from src.data import read_clean_orders
    f = build_features(read_clean_orders())
    f.to_csv(FEATURES_CSV, index=False)
    print("features", f.shape, "->", FEATURES_CSV)
