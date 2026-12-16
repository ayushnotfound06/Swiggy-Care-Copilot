"""Part F - start the API locally, send real requests, time batch vs real-time prediction, write docs/api_log.md.

Run:  python -m src.api_log
"""
import json
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import requests

from src.data import CLEAN_ORDERS, md_table
from src.predict import predict_batch, predict_one

BASE = "http://127.0.0.1:8000"
CMD = ["python", "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8000"]


def call(method, path, payload=None):
    t = time.perf_counter()
    r = requests.request(method, BASE + path, json=payload, timeout=120)
    ms = (time.perf_counter() - t) * 1000
    try:
        body = r.json()
    except Exception:
        body = r.text
    return r.status_code, body, ms


def block(title, method, path, payload):
    code, body, ms = call(method, path, payload)
    shown = json.dumps(body, indent=2)
    if len(shown) > 2500:
        shown = shown[:2500] + "\n... (trace truncated in this log)"
    return [f"**{title}**", "", f"`{method} {path}` -> HTTP {code}, **{ms:.1f} ms**", "", "Request:", "```json",
            json.dumps(payload, indent=2) if payload is not None else "(no body)", "```", "Response:", "```json", shown, "```", ""]


def main():
    orders = pd.read_csv(CLEAN_ORDERS)
    cols = ["customer_id", "order_id", "order_date", "order_hour", "city", "city_tier", "cuisine_category", "membership_level",
            "payment_mode", "weather", "items_count", "order_value_inr", "delivery_distance_km", "promised_eta_min",
            "actual_delivery_min", "restaurant_rating", "customer_age", "customer_tenure_days", "orders_last_90d",
            "avg_order_value_inr"]
    def payload(i):
        d = json.loads(orders.iloc[i][cols].to_json())
        return d
    proc = subprocess.Popen(CMD, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    L = ["# API log (Part F)", "", "Server start command (from the repository root):", "", "```", "uvicorn app:app --host 127.0.0.1 --port 8000", "```",
         f"(this script started it with `{' '.join(CMD)}` and called it over http://127.0.0.1:8000; localhost only).", ""]
    try:
        for _ in range(60):
            try:
                if requests.get(BASE + "/health", timeout=2).status_code == 200:
                    break
            except Exception:
                time.sleep(1)
        L += block("GET /health", "GET", "/health", None)
        bad = payload(1); bad["order_hour"] = 31; bad.pop("customer_id")
        L += ["## POST /predict-risk", ""]
        L += block("Valid request 1", "POST", "/predict-risk", payload(0))
        L += block("Valid request 2 (missing rating and age are filled with the training medians)", "POST", "/predict-risk",
                   {**payload(2), "restaurant_rating": None, "customer_age": None})
        L += block("Invalid request (order_hour 31 and customer_id missing) - rejected with 422", "POST", "/predict-risk", bad)
        L += ["## POST /triage", ""]
        L += block("Valid request 1", "POST", "/triage", {"text": "my order has not arrived and it is late"})
        L += block("Valid request 2", "POST", "/triage", {"text": "money got debited but the order was not confirmed https://x.co/1 #angry"})
        L += block("Invalid request (blank text) - rejected with 422", "POST", "/triage", {"text": "   "})
        L += ["## POST /ask", ""]
        L += block("Valid request 1", "POST", "/ask", {"message": "Hi, I am Aarav from Pune.", "session_id": "demo"})
        L += block("Valid request 2 (same session: the order ID is remembered later)", "POST", "/ask",
                   {"message": "My order ORD000266 was very late.", "session_id": "demo"})
        L += block("Valid request 3 (policy question)", "POST", "/ask", {"message": "How long does a card refund take?", "session_id": "demo"})
        L += block("Invalid request (blank message, no session_id) - rejected with 422", "POST", "/ask", {"message": "  "})
    finally:
        proc.terminate()
    # ---- batch vs real-time
    recs = orders.drop(columns=["refund_requested"]).head(100).to_dict("records")
    predict_one(recs[0])  # warm-up (model load)
    t = time.perf_counter()
    for r in recs:
        predict_one(r)
    one_ms = (time.perf_counter() - t) * 1000 / 100
    out = tempfile.NamedTemporaryFile(suffix=".csv", delete=False).name
    t = time.perf_counter()
    res = predict_batch(CLEAN_ORDERS, out)
    batch_s = time.perf_counter() - t
    mem_p = res["risk_probability"].to_numpy()
    diff = max(abs(predict_one(r) - mem_p[i]) for i, r in enumerate(orders.drop(columns=["refund_requested"]).head(20).to_dict("records")))
    reread = pd.read_csv(out)["risk_probability"].to_numpy()
    L += ["## Batch versus real-time prediction", "",
          md_table(pd.DataFrame([{"mode": "predict_one (real time)", "total time": f"{one_ms:.2f} ms avg of 100 calls", "per-order time (ms)": one_ms},
                                 {"mode": f"predict_batch ({len(res)} orders)", "total time": f"{batch_s*1000:.0f} ms (one call)",
                                  "per-order time (ms)": batch_s * 1000 / len(res)}]), index=False, floatfmt="{:.4f}"), "",
          f"Agreement check on 20 orders: max |predict_batch - predict_one| = {diff:.2e} (limit 1e-9: **{diff < 1e-9}**); "
          f"max difference to the re-read CSV over all orders = {np.abs(reread - mem_p).max():.2e} (limit 1e-6).", "",
          "**Which mode for which use case**", "",
          "* Use **batch** for the nightly list of orders to check proactively and for weekly monitoring: thousands of orders are "
          "scored in one vectorised call at a tiny cost per order, and nobody is waiting.",
          "* Use **real time (`predict_one` / `/predict-risk`)** when an agent or care executive needs a score inside a live chat or "
          "ticket (`predict_refund_risk` tool): one order, immediate answer.",
          "* Single calls pay per-call overhead (feature building, model call), so scoring a whole file by calling `predict_one` in a loop would be wasteful.",
          "* High-risk flags from either mode go to a human reviewer (P12) before any automatic rejection."]
    open("docs/api_log.md", "w").write("\n".join(L) + "\n")
    json.dump({"predict_one_ms": one_ms, "batch_total_ms": batch_s * 1000, "batch_per_order_ms": batch_s * 1000 / len(res)},
              open("data/processed/results_api.json", "w"), indent=2)
    print("wrote docs/api_log.md")


if __name__ == "__main__":
    main()
