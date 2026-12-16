# API log (Part F)

Server start command (from the repository root):

```
uvicorn app:app --host 127.0.0.1 --port 8000
```
(this script started it with `python -m uvicorn app:app --host 127.0.0.1 --port 8000` and called it over http://127.0.0.1:8000; localhost only).

**GET /health**

`GET /health` -> HTTP 200, **1.6 ms**

Request:
```json
(no body)
```
Response:
```json
{
  "status": "ok",
  "model_version": "v2"
}
```

## POST /predict-risk

**Valid request 1**

`POST /predict-risk` -> HTTP 200, **2113.5 ms**

Request:
```json
{
  "customer_id": "C0878",
  "order_id": "ORD001627",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766
}
```
Response:
```json
{
  "risk_probability": 0.253215,
  "threshold": 0.2,
  "high_risk": true,
  "model_version": "v2"
}
```

**Valid request 2 (missing rating and age are filled with the training medians)**

`POST /predict-risk` -> HTTP 200, **55.1 ms**

Request:
```json
{
  "customer_id": "C0361",
  "order_id": "ORD003630",
  "order_date": "2026-02-27",
  "order_hour": 23,
  "city": "Delhi",
  "city_tier": "Metro",
  "cuisine_category": "Fast Food",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 3,
  "order_value_inr": 241,
  "delivery_distance_km": 3.4,
  "promised_eta_min": 25,
  "actual_delivery_min": 25,
  "restaurant_rating": null,
  "customer_age": null,
  "customer_tenure_days": 555,
  "orders_last_90d": 15,
  "avg_order_value_inr": 290
}
```
Response:
```json
{
  "risk_probability": 0.037853,
  "threshold": 0.2,
  "high_risk": false,
  "model_version": "v2"
}
```

**Invalid request (order_hour 31 and customer_id missing) - rejected with 422**

`POST /predict-risk` -> HTTP 422, **27.0 ms**

Request:
```json
{
  "order_id": "ORD001259",
  "order_date": "2026-06-17",
  "order_hour": 31,
  "city": "Jaipur",
  "city_tier": "Tier-2",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 276,
  "delivery_distance_km": 6.5,
  "promised_eta_min": 44,
  "actual_delivery_min": 55,
  "restaurant_rating": 4.1,
  "customer_age": 21.0,
  "customer_tenure_days": 633,
  "orders_last_90d": 21,
  "avg_order_value_inr": 337
}
```
Response:
```json
{
  "detail": [
    {
      "type": "missing",
      "loc": [
        "body",
        "customer_id"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD001259",
        "order_date": "2026-06-17",
        "order_hour": 31,
        "city": "Jaipur",
        "city_tier": "Tier-2",
        "cuisine_category": "North Indian",
        "membership_level": "Gold",
        "payment_mode": "UPI",
        "weather": "Clear",
        "items_count": 4,
        "order_value_inr": 276,
        "delivery_distance_km": 6.5,
        "promised_eta_min": 44,
        "actual_delivery_min": 55,
        "restaurant_rating": 4.1,
        "customer_age": 21.0,
        "customer_tenure_days": 633,
        "orders_last_90d": 21,
        "avg_order_value_inr": 337
      }
    },
    {
      "type": "less_than_equal",
      "loc": [
        "body",
        "order_hour"
      ],
      "msg": "Input should be less than or equal to 23",
      "input": 31,
      "ctx": {
        "le": 23
      }
    }
  ]
}
```

## POST /triage

**Valid request 1**

`POST /triage` -> HTTP 200, **24495.2 ms**

Request:
```json
{
  "text": "my order has not arrived and it is late"
}
```
Response:
```json
{
  "category": "late_delivery",
  "confidence": 0.9999
}
```

**Valid request 2**

`POST /triage` -> HTTP 200, **143.7 ms**

Request:
```json
{
  "text": "money got debited but the order was not confirmed https://x.co/1 #angry"
}
```
Response:
```json
{
  "category": "payment_failure",
  "confidence": 0.9994
}
```

**Invalid request (blank text) - rejected with 422**

`POST /triage` -> HTTP 422, **19.1 ms**

Request:
```json
{
  "text": "   "
}
```
Response:
```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": [
        "body",
        "text"
      ],
      "msg": "Value error, text must not be blank",
      "input": "   ",
      "ctx": {
        "error": {}
      }
    }
  ]
}
```

## POST /ask

**Valid request 1**

`POST /ask` -> HTTP 200, **291.5 ms**

Request:
```json
{
  "message": "Hi, I am Aarav from Pune.",
  "session_id": "demo"
}
```
Response:
```json
{
  "answer": "Nice to meet you, Aarav from Pune. I have noted your details. Tell me about an order or ask me a care-policy question. [MEMORY]",
  "trace": [
    {
      "thought": "R5: the customer only introduces themselves; I store the details in key facts and greet them.",
      "action": "update_key_facts",
      "action_input": {
        "name": "Aarav",
        "city": "Pune"
      },
      "observation": {
        "name": "Aarav",
        "city": "Pune"
      }
    },
    {
      "thought": "Feed the tool results to the (mock) LLM through build_prompt and answer only from the context.",
      "action": "mock_llm",
      "action_input": {
        "path": "R5",
        "context_sources": [
          "MEMORY"
        ],
        "sufficient": true
      },
      "observation": "Nice to meet you, Aarav from Pune. I have noted your details. Tell me about an order or ask me a care-policy question. [MEMORY]"
    }
  ],
  "session_id": "demo",
  "tools_called": []
}
```

**Valid request 2 (same session: the order ID is remembered later)**

`POST /ask` -> HTTP 200, **776.5 ms**

Request:
```json
{
  "message": "My order ORD000266 was very late.",
  "session_id": "demo"
}
```
Response:
```json
{
  "answer": "Order ORD000266 (Bengaluru, UPI): promised 30 min, delivered in 134 min, delay 104 min. Late-delivery compensation under P01: INR 100. Refund-risk score 0.82 is at or above the review threshold, so a person reviews it before any automatic rejection (P12). [P01]",
  "trace": [
    {
      "thought": "R6: well-formed order ID ORD000266 (in the message); fetch the order first (class label 'late_delivery' only informs the policy path).",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Apply policy P01 to the delay of this order.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "A valid order ID may also be scored for refund risk (P12: high risk goes to a human).",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.8232,
        "high_risk": true,
        "threshold": 0.2
      }
    },
    {
      "thought": "Feed the tool results to the (mock) LLM through build_prompt and answer only from the context.",
      "action": "mock_llm",
      "action_input": {
        "path": "R6",
        "context_sources": [
          "P01"
        ],
        "sufficient": true
      },
      "observation": "Order ORD000266 (Bengaluru, UPI): promised 30 min, delivered in 134 min, delay 104 min. Late-delivery compensation under P01: INR 100. Refund-risk score 0.82 is at or above the review threshold, so a person reviews it before any automatic rejection (P12). [P01]"
    }
  ],
  "session_id": "demo",
  "tools_called": [
    "get_order_details",
    "check_delay_compensation",
    "predict_refund_risk"
  ]
}
```

**Valid request 3 (policy question)**

`POST /ask` -> HTTP 200, **690.4 ms**

Request:
```json
{
  "message": "How long does a card refund take?",
  "session_id": "demo"
}
```
Response:
```json
{
  "answer": "Refund Timelines. Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
  "trace": [
    {
      "thought": "R7: no order ID involved; class 'refund_status' routes this to the policy-question path, so I search the handbook.",
      "action": "search_policy",
      "action_input": {
        "query": "How long does a card refund take?"
      },
      "observation": [
        {
          "chunk_id": "P02",
          "score": 0.711
        },
        {
          "chunk_id": "P05",
          "score": 0.414
        },
        {
          "chunk_id": "P01",
          "score": 0.4
        }
      ]
    },
    {
      "thought": "Feed the tool results to the (mock) LLM through build_prompt and answer only from the context.",
      "action": "mock_llm",
      "action_input": {
        "path": "R7",
        "context_sources": [
          "P02",
          "P05",
          "P01"
        ],
        "sufficient": true
      },
      "observation": "Refund Timelines. Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]"
    }
  ],
  "session_id": "demo",
  "tools_called": [
    "search_policy"
  ]
}
```

**Invalid request (blank message, no session_id) - rejected with 422**

`POST /ask` -> HTTP 422, **20.3 ms**

Request:
```json
{
  "message": "  "
}
```
Response:
```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": [
        "body",
        "message"
      ],
      "msg": "Value error, message must not be blank",
      "input": "  ",
      "ctx": {
        "error": {}
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "session_id"
      ],
      "msg": "Field required",
      "input": {
        "message": "  "
      }
    }
  ]
}
```

## Batch versus real-time prediction

| mode | total time | per-order time (ms) |
|---|---|---|
| predict_one (real time) | 10.56 ms avg of 100 calls | 10.5561 |
| predict_batch (4000 orders) | 32 ms (one call) | 0.0079 |

Agreement check on 20 orders: max |predict_batch - predict_one| = 0.00e+00 (limit 1e-9: **True**); max difference to the re-read CSV over all orders = 2.78e-08 (limit 1e-6).

**Which mode for which use case**

* Use **batch** for the nightly list of orders to check proactively and for weekly monitoring: thousands of orders are scored in one vectorised call at a tiny cost per order, and nobody is waiting.
* Use **real time (`predict_one` / `/predict-risk`)** when an agent or care executive needs a score inside a live chat or ticket (`predict_refund_risk` tool): one order, immediate answer.
* Single calls pay per-call overhead (feature building, model call), so scoring a whole file by calling `predict_one` in a loop would be wasteful.
* High-risk flags from either mode go to a human reviewer (P12) before any automatic rejection.
