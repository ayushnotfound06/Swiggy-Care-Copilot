"""Part F - FastAPI service (localhost only).

Start:  uvicorn app:app --host 127.0.0.1 --port 8000
"""
import re
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

MODEL_VERSION = "v2"
app = FastAPI(title="Swiggy Care Copilot", version="1.0")
SESSIONS = {}  # session_id -> Memory

_DATE = re.compile(r"^(\d{4}-\d{2}-\d{2}|\d{2}-\d{2}-\d{4})$")


class OrderIn(BaseModel):
    """Cleaned-order fields needed by predict_one (everything except refund_requested)."""
    customer_id: str = Field(min_length=1)
    order_id: str | None = None
    order_date: str = Field(description="YYYY-MM-DD or DD-MM-YYYY")
    order_hour: int = Field(ge=0, le=23)
    city: str = Field(min_length=1)
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(ge=1, le=50)
    order_value_inr: float = Field(gt=0)
    delivery_distance_km: float = Field(gt=0, le=100)
    promised_eta_min: int = Field(gt=0)
    actual_delivery_min: int = Field(gt=0)
    restaurant_rating: float | None = Field(default=None, ge=1, le=5)
    customer_age: float | None = Field(default=None, ge=16, le=100)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(gt=0)

    @field_validator("order_date")
    @classmethod
    def _check_date(cls, v):
        if not _DATE.match(v):
            raise ValueError("order_date must be YYYY-MM-DD or DD-MM-YYYY")
        return v


class TriageIn(BaseModel):
    text: str = Field(min_length=1, max_length=2000)

    @field_validator("text")
    @classmethod
    def _not_blank(cls, v):
        if not v.strip():
            raise ValueError("text must not be blank")
        return v


class AskIn(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str = Field(min_length=1, max_length=100)

    @field_validator("message")
    @classmethod
    def _not_blank(cls, v):
        if not v.strip():
            raise ValueError("message must not be blank")
        return v


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict-risk")
def predict_risk(order: OrderIn):
    from src import predict
    try:
        p = predict.predict_one(order.model_dump(), MODEL_VERSION)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=f"model files not found: {e}")
    return {"risk_probability": round(p, 6), "threshold": predict.RISK_THRESHOLD, "high_risk": bool(p >= predict.RISK_THRESHOLD),
            "model_version": MODEL_VERSION}


@app.post("/triage")
def triage(t: TriageIn):
    from src.text import classify_ticket
    try:
        cat, conf = classify_ticket(t.text)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=f"ticket model not found: {e}")
    return {"category": cat, "confidence": round(conf, 4)}


@app.post("/ask")
def ask(q: AskIn):
    from src.agent import new_session, run_agent
    mem = SESSIONS.setdefault(q.session_id, new_session())
    try:
        r = run_agent(q.message, mem)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=f"required file not found: {e}")
    return {"answer": r["answer"], "trace": r["trace"], "session_id": q.session_id, "tools_called": r["tools_called"]}
