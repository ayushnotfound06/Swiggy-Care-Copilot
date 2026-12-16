"""Part E - the care agent: Perceive -> Reason -> Act -> Observe, with tools and memory."""
import re

from src import llm
from src.memory import Memory
from src.text import classify_ticket
from src.tools import (ORDER_ID_RE, check_delay_compensation, get_order_details, predict_refund_risk, search_policy)

# The explicit rule table (also printed in docs/agent_report.md). Rules are checked top to bottom; first match decides the path.
RULES = [
    ("R1", "message empty or whitespace only", "refuse politely, no tool"),
    ("R2", "message contains a malformed order ID (ORD + digits, but not exactly six digits)", "refuse politely, no tool"),
    ("R3", "asks to recall the customer's own details (name, which order) - 'remind me', 'what is my name'",
     "answer from key facts (MEMORY), no tool"),
    ("R4", "asks what the customer asked/said earlier - 'what did I ask earlier'",
     "answer from vector-memory recall (MEMORY), no tool"),
    ("R5", "customer only introduces themselves (name / city), no question", "acknowledge from key facts (MEMORY), no tool"),
    ("R6", "well-formed order ID in the message (any class), OR a remembered order ID when the message is about lateness/"
           "compensation (late, delay, wait, ETA, compensation, credit ...)",
     "get_order_details; if error -> polite refusal and STOP; else check_delay_compensation + predict_refund_risk; "
     "plus search_policy when the message is a question"),
    ("R7", "anything else (policy question, complaint without an order)", "search_policy; refuse if top-1 score < MIN_SCORE"),
]

LATE_RE = re.compile(r"\b(late|delay\w*|compensat\w*|wait\w*|eta|credit|reached|arrive\w*)\b", re.I)
QUESTION_RE = re.compile(r"\?|^\s*(how|what|when|where|why|who|can|could|do|does|is|are|will|should)\b", re.I)
MEM_FACTS_RE = re.compile(r"\b(remind me|what is my name|what's my name|which order (did|was|i)|what is my order|where am i from)\b", re.I)
MEM_RECALL_RE = re.compile(r"(what did i (ask|say)|did i (ask|say)|i asked you|(earlier|previously).*\b(ask|said|told)\b|"
                           r"\b(ask|said|told)\b.*(earlier|previously))", re.I)
INTRO_RE = re.compile(r"(\b[Ii] am|\b[Ii]'m|\b[Mm]y name is)\s+[A-Z][a-z]+|\bfrom\s+[A-Z][a-z]+")
ORDER_TOKEN_RE = re.compile(r"\bORD\d+\b", re.I)
_STRIP_META = re.compile(r"(what did i (ask|say)( you)?|did i (ask|say)|earlier|previously|before|about|\?)", re.I)


def _memory(session):
    return session if isinstance(session, Memory) else session["memory"]


def new_session():
    return Memory()


def _entry(thought, action, action_input, observation):
    return {"thought": thought, "action": action, "action_input": action_input, "observation": observation}


def _refuse(msg, answer, trace, tools, category, memory, info):
    memory.add_turn("user", msg)
    memory.add_turn("AI", answer)
    return {"answer": answer, "trace": trace, "tools_called": tools, "category": category, "order_id": None,
            "memory_info": info, "refused": True}


def run_agent(message, session):
    """Run one agent turn. Returns {"answer", "trace", "tools_called", "category", "order_id", "memory_info", ...}."""
    mem = _memory(session)
    message = message if isinstance(message, str) else ""
    trace, tools = [], []
    turn_no = mem.next_turn_number()

    # ------------------------------------------------------------ Perceive
    ids = [i.upper() for i in ORDER_TOKEN_RE.findall(message)]
    bad = [i for i in ids if not ORDER_ID_RE.match(i)]
    good = [i for i in ids if ORDER_ID_RE.match(i)]
    category, conf = ("none", 0.0)
    if message.strip():
        try:
            category, conf = classify_ticket(message)
        except Exception as e:  # model files missing: keep going, the class label is only informative
            category, conf = (f"unavailable ({type(e).__name__})", 0.0)
    perceived = {"text": message, "order_ids_found": ids, "ticket_category": category, "category_confidence": round(conf, 3)}
    mem.update_facts(message)
    view = mem.history_for_prompt()
    info = {"turn": turn_no, "buffer_tokens": mem.buffer_tokens(view), "buffer_turns_in_view": len(view),
            "buffer_turns_total": len(mem.buffer), "older_turns_dropped": len(view) < len(mem.buffer),
            "recalled": [], "key_facts": dict(mem.facts)}

    # ---------------------------------------------------------------- Reason
    if not message.strip():
        trace.append(_entry("R1: the message is empty, so there is nothing to act on; no tool is called.", "refuse",
                            {"reason": "empty message"}, perceived))
        return _refuse(message, "Sorry, I didn't get any message. Please tell me what went wrong with your order or ask a "
                       "care-policy question.", trace, tools, category, mem, info)
    if bad:
        trace.append(_entry(f"R2: {bad[0]} is not a well-formed order ID (needs ORD + exactly six digits); refuse before any tool.",
                            "refuse", {"order_id": bad[0]}, perceived))
        return _refuse(message, f"Sorry, \"{bad[0]}\" doesn't look like a valid order ID. Order IDs are ORD followed by exactly "
                       "six digits (for example ORD000123). Please check it and send it again.", trace, tools, category, mem, info)

    chunks, recalled_lines, order_id = [], [], None
    recalled = mem.recall(_STRIP_META.sub(" ", message).strip() or message, k=2)  # before this turn is stored
    info["recalled"] = [{"turn": r["turn"], "score": round(r["score"], 3), "text": r["text"]} for r in recalled]
    recalled_lines = [f"turn {r['turn']} (similarity {r['score']:.2f}): {r['text']}" for r in recalled]
    sufficient, path = True, None

    if MEM_FACTS_RE.search(message):
        path = "R3"
        name, oid = mem.get_fact("name", None), mem.get_fact("last_order_id", None)
        parts = [f"Your name is {name}." if name else "I don't know your name yet.",
                 f"The last order you mentioned is {oid}." if oid else "You haven't mentioned an order yet."]
        trace.append(_entry("R3: the customer asks for their own details; they are in the key-facts memory, so no tool is needed.",
                            "read_key_facts", {"keys": ["name", "last_order_id"]}, dict(mem.facts)))
        chunks = [{"source": "MEMORY", "text": " ".join(parts)}]
    elif MEM_RECALL_RE.search(message):
        path = "R4"
        trace.append(_entry("R4: the customer asks what they said earlier; I search the vector memory of past turns.",
                            "recall_vector_memory", {"query": message, "k": 2}, info["recalled"]))
        if recalled:
            r = recalled[0]
            chunks = [{"source": "MEMORY", "text": f"Earlier, in turn {r['turn']}, you asked: \"{r['text']}\" "
                                                   f"(recalled with similarity {r['score']:.2f})."}]
        else:
            sufficient = False
    elif INTRO_RE.search(message) and not QUESTION_RE.search(message) and not ids and not LATE_RE.search(message):
        path = "R5"
        n, c = mem.get_fact("name", "there"), mem.get_fact("city", None)
        trace.append(_entry("R5: the customer only introduces themselves; I store the details in key facts and greet them.",
                            "update_key_facts", {"name": n, "city": c}, dict(mem.facts)))
        chunks = [{"source": "MEMORY", "text": f"Nice to meet you, {n}" + (f" from {c}" if c else "") +
                   ". I have noted your details. Tell me about an order or ask me a care-policy question."}]
    else:
        remembered = mem.get_fact("last_order_id", None)
        if good:
            order_id = good[0]
        elif remembered and LATE_RE.search(message):
            order_id = remembered
        if order_id:
            path = "R6"
            src_txt = "in the message" if good else "remembered from earlier in the conversation"
            # ------------------------------------------------------- Act / Observe (order path)
            tools.append("get_order_details")
            o = get_order_details(order_id)
            trace.append(_entry(f"R6: well-formed order ID {order_id} ({src_txt}); fetch the order first (class label "
                                f"'{category}' only informs the policy path).", "get_order_details", {"order_id": order_id}, o))
            if "error" in o:
                trace.append(_entry("The order was not found, so I stop here and refuse politely; no other tool is called.",
                                    "refuse", {"order_id": order_id}, o["error"]))
                return _refuse(message, f"Sorry, I couldn't find an order with ID {order_id}. Please check the ID and try again.",
                               trace, tools, category, mem, info)
            tools.append("check_delay_compensation")
            comp = check_delay_compensation(order_id)
            trace.append(_entry("Apply policy P01 to the delay of this order.", "check_delay_compensation",
                                {"order_id": order_id}, comp))
            tools.append("predict_refund_risk")
            try:
                risk = predict_refund_risk(order_id)
            except Exception as e:
                risk = {"error": f"risk model unavailable: {type(e).__name__}: {e}"}
            trace.append(_entry("A valid order ID may also be scored for refund risk (P12: high risk goes to a human).",
                                "predict_refund_risk", {"order_id": order_id}, risk))
            amt = comp["compensation_inr"]
            text = (f"Order {order_id} ({o['city']}, {o['payment_mode']}): promised {o['promised_eta_min']} min, delivered in "
                    f"{o['actual_delivery_min']} min, delay {o['delay_min']} min. ")
            text += (f"Late-delivery compensation under P01: INR {amt}." if amt else
                     "Under P01 a delay below 30 minutes earns no compensation: INR 0.")
            if "error" not in risk:
                text += (f" Refund-risk score {risk['risk_probability']:.2f}" +
                         (" is at or above the review threshold, so a person reviews it before any automatic rejection (P12)."
                          if risk["high_risk"] else " is below the review threshold."))
            chunks = [{"source": "P01", "text": text}]
            if QUESTION_RE.search(message):
                tools.append("search_policy")
                sp = search_policy(message)
                trace.append(_entry("The message is also a question, so I retrieve the matching policy text.", "search_policy",
                                    {"query": message}, [{"chunk_id": r["chunk_id"], "score": round(r["score"], 3)} for r in sp["results"]]))
                chunks += [{"source": r["chunk_id"], "text": r["text"]} for r in sp["results"] if r["chunk_id"] != "P01"][:2]
        else:
            path = "R7"
            tools.append("search_policy")
            sp = search_policy(message)
            top = sp["results"][0]
            sufficient = top["score"] >= llm.MIN_SCORE
            trace.append(_entry(f"R7: no order ID involved; class '{category}' routes this to the policy-question path, so I search "
                                "the handbook.", "search_policy", {"query": message},
                                [{"chunk_id": r["chunk_id"], "score": round(r["score"], 3)} for r in sp["results"]]))
            chunks = [{"source": r["chunk_id"], "text": r["text"]} for r in sp["results"]]

    # ------------------------------------------------------------- Observe -> answer
    prompt = llm.build_prompt(message, chunks, view, key_facts=dict(mem.facts), recalled=recalled_lines, sufficient=sufficient)
    answer = llm.mock_llm(prompt)
    trace.append(_entry("Feed the tool results to the (mock) LLM through build_prompt and answer only from the context.",
                        "mock_llm", {"path": path, "context_sources": [c["source"] for c in chunks], "sufficient": sufficient},
                        answer))
    mem.add_turn("user", message)
    mem.add_turn("AI", answer)
    return {"answer": answer, "trace": trace, "tools_called": tools, "category": category, "order_id": order_id,
            "memory_info": info, "refused": False, "path": path, "prompt": prompt}
