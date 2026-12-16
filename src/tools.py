"""Part E - the four agent tools (plain functions returning dictionaries)."""
import re

import pandas as pd

from src.data import CLEAN_ORDERS

ORDER_ID_RE = re.compile(r"^ORD\d{6}$")
_ORDERS = {}


def _orders():
    if "df" not in _ORDERS:
        _ORDERS["df"] = pd.read_csv(CLEAN_ORDERS, parse_dates=["order_date"]).set_index("order_id", drop=False)
    return _ORDERS["df"]


def get_order_details(order_id):
    """Look an order up in data/processed/orders_clean.csv.

    Returns order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min, order_value_inr and
    membership_level, or {"error": ...} when the ID is malformed (must be ORD + exactly six digits) or not found."""
    if not isinstance(order_id, str) or not ORDER_ID_RE.match(order_id):
        return {"error": f"malformed order ID {order_id!r}: expected ORD followed by exactly six digits"}
    df = _orders()
    if order_id not in df.index:
        return {"error": f"order {order_id} not found"}
    r = df.loc[order_id]
    return {"order_id": order_id, "city": str(r["city"]), "payment_mode": str(r["payment_mode"]),
            "promised_eta_min": int(r["promised_eta_min"]), "actual_delivery_min": int(r["actual_delivery_min"]),
            "delay_min": int(r["actual_delivery_min"] - r["promised_eta_min"]),
            "order_value_inr": int(r["order_value_inr"]), "membership_level": str(r["membership_level"])}


def check_delay_compensation(order_id):
    """Apply policy P01: delay >= 60 min -> INR 100; delay >= 30 min -> INR 50; otherwise INR 0.

    Returns order_id, delay_min, compensation_inr and policy_id ("P01"), or {"error": ...}."""
    o = get_order_details(order_id)
    if "error" in o:
        return o
    d = o["delay_min"]
    amount = 100 if d >= 60 else 50 if d >= 30 else 0
    return {"order_id": order_id, "delay_min": d, "compensation_inr": amount, "policy_id": "P01"}


def predict_refund_risk(order_id):
    """Refund-risk probability from models/model_v2.pkl (features built with the Part A functions).

    Returns order_id, risk_probability, high_risk (probability >= RISK_THRESHOLD) and threshold, or {"error": ...}."""
    o = get_order_details(order_id)
    if "error" in o:
        return o
    from src import predict
    row = _orders().loc[order_id].drop(labels=["refund_requested"]).to_dict()
    p = predict.predict_one(row, "v2")
    return {"order_id": order_id, "risk_probability": round(p, 4), "high_risk": bool(p >= predict.RISK_THRESHOLD),
            "threshold": predict.RISK_THRESHOLD}


def search_policy(query):
    """Top-3 policy chunks for a query (Part D retrieval): {"query", "results": [{chunk_id, text, score}, ...]}."""
    from src.rag import retrieve
    return {"query": query, "results": retrieve(query, k=3)}
