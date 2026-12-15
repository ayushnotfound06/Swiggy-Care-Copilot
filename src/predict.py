"""Parts B and F - loading models and predicting refund risk (single order and batch)."""
import json
import os

import joblib
import numpy as np
import pandas as pd

from src.data import load_cleaning_stats
from src.features import build_features, to_model_matrix
from src.segments import CUSTOMER_SEGMENTS_CSV, SEGMENTER_PATH, assign_segment

# Cheapest threshold of the cost table in docs/modelling_report.md (this line is rewritten by src/train.py).
RISK_THRESHOLD = 0.2

MODEL_PATHS = {"v1": os.path.join("models", "model_v1.pkl"), "v2": os.path.join("models", "model_v2.pkl")}
FEATURE_COLUMNS_JSON = os.path.join("models", "feature_columns.json")
_CACHE = {}


def load_model(version="v2"):
    """Load models/model_v1.pkl or models/model_v2.pkl (version 'v1' or 'v2')."""
    if version not in MODEL_PATHS:
        raise ValueError(f"unknown model version {version!r}; use 'v1' or 'v2'")
    if version not in _CACHE:
        _CACHE[version] = joblib.load(MODEL_PATHS[version])
    return _CACHE[version]


def _feature_columns():
    with open(FEATURE_COLUMNS_JSON) as f:
        return json.load(f)


def _parse_dates(s):
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    try:
        return pd.to_datetime(s, format="%Y-%m-%d")
    except ValueError:
        return pd.to_datetime(s, format="%d-%m-%Y")


def _model_frame(df):
    """Cleaned-order columns (no refund_requested needed) -> model matrix with the training columns."""
    df = df.copy()
    st = load_cleaning_stats()
    for col, key in [("restaurant_rating", "fill_restaurant_rating"), ("customer_age", "fill_customer_age")]:
        if col not in df:
            df[col] = np.nan
        df[col] = df[col].fillna(st[key])
    if "is_high_value_order" not in df:
        df["is_high_value_order"] = ((df["order_value_inr"] < st["order_value_lower_fence"])
                                     | (df["order_value_inr"] > st["order_value_upper_fence"]))
    df["order_date"] = _parse_dates(df["order_date"])
    feats = build_features(df)
    seg = pd.read_csv(CUSTOMER_SEGMENTS_CSV).set_index("customer_id")["segment"]
    feats["segment"] = feats["customer_id"].map(seg)
    missing = feats["segment"].isna()
    if missing.any():  # unseen customer: assign from the order's own customer columns
        sg = joblib.load(SEGMENTER_PATH)
        feats.loc[missing, "segment"] = [assign_segment(sg, r) for _, r in feats[missing].iterrows()]
    n_seg = joblib.load(SEGMENTER_PATH)["n_segments"]
    X = to_model_matrix(feats.astype({"segment": int}), n_seg)
    return X[_feature_columns()]


def _proba(df, version="v2"):
    return load_model(version).predict_proba(_model_frame(df))[:, 1]


def predict_one(order_dict, version="v2"):
    """Risk probability (float) for ONE cleaned order given as a dict (immediate, real-time use)."""
    return float(_proba(pd.DataFrame([order_dict]), version)[0])


def predict_batch(input_csv, output_csv, version="v2"):
    """Score every order of a CSV of cleaned orders; write risk_probability and high_risk to output_csv.

    Returns a DataFrame with order_id (if present), risk_probability and high_risk."""
    df = pd.read_csv(input_csv)
    p = _proba(df.drop(columns=["refund_requested"], errors="ignore"), version)
    out = pd.DataFrame({"order_id": df["order_id"] if "order_id" in df else np.arange(len(df)),
                        "risk_probability": p, "high_risk": p >= RISK_THRESHOLD})
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    out.to_csv(output_csv, index=False)
    return out
