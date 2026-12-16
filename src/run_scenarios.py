"""Part E - run the scripted 12-turn session, the three validation cases and the 8 scenarios; write docs/agent_report.md.

Run:  python -m src.run_scenarios
"""
import json
import os

import pandas as pd

from src.agent import RULES, new_session, run_agent
from src.data import md_table
from src.memory import MAX_CONTEXT_TOKENS

SESSION = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]

SCENARIOS = [
    ("ORD000266 was delivered so late, what do I get?", dict(delay=104, inr=100, policy="P01")),
    ("Order ORD000047 arrived late", dict(delay=58, inr=50, policy="P01")),
    ("ORD000009 reached after a long wait", dict(delay=30, inr=50, policy="P01")),
    ("ORD000001 was a bit late", dict(delay=29, inr=0)),
    ("ORD000002 was fine, just checking the status", dict(delay=8, inr=0)),
    ("ORD999999 never reached me", dict(only=["get_order_details"])),
    ("Where is ORD00026?", dict(only=[])),
    ("How long does a card refund take?", dict(search=True, cite="P02")),
]
SCENARIO_NOTES = ["promised 30, actual 134", "promised 41, actual 99", "promised 37, actual 67", "promised 31, actual 60",
                  "promised 29, actual 37", "", "", ""]


def tool_obs(res, name):
    for e in res["trace"]:
        if e["action"] == name:
            return e["observation"]
    return None


def supplier(res):
    p = res.get("path")
    return {"R3": "key facts (MEMORY)", "R4": "vector memory recall (MEMORY)", "R5": "key facts (MEMORY)",
            "R6": "tools: " + ", ".join(res["tools_called"]) + " (order id from "
                  + ("key facts" if res["memory_info"]["key_facts"].get("last_order_id") and not res["order_id"] is None
                     and res["order_id"] == res["memory_info"]["key_facts"].get("last_order_id") else "message") + ")",
            "R7": "tool: search_policy (policy retrieval)"}.get(p, "refusal (no tool)" if res.get("refused") else "-")


def main():
    L = ["# Agent report (Part E)", "", "## 1. Architecture and rule table", "",
         "`run_agent(message, session)` performs **Perceive** (raw text, order IDs by regular expression, ticket category from "
         "`classify_ticket`), **Reason** (validate, then choose tools with the rule table below; every step records a Thought), "
         "**Act** (call the tools) and **Observe** (tool results become Context chunks in `build_prompt`; `mock_llm` answers). "
         "Each trace entry has `thought`, `action`, `action_input`, `observation`. The table is the `RULES` list in `src/agent.py`.", "",
         md_table(pd.DataFrame(RULES, columns=["rule", "condition (checked top to bottom)", "action"]), index=False), "",
         "The class label only decides the policy-question path (R7); any well-formed order ID triggers `get_order_details` and "
         "`check_delay_compensation` regardless of class (R6). Memory is read before the prompt is built: key facts, the "
         f"buffer view (at most {MAX_CONTEXT_TOKENS} approximated tokens) and the two most similar recalled turns are all put in the prompt.", ""]
    # ---- validation behaviour
    L += ["## 2. Validation behaviour (polite refusals)", ""]
    vrows = []
    for label, msg in [("malformed order ID", "Where is ORD00026?"), ("empty message", "   "), ("unknown order ID", "ORD999999 never reached me")]:
        r = run_agent(msg, new_session())
        vrows.append({"case": label, "message": repr(msg), "tools called": r["tools_called"] or "none", "answer": r["answer"]})
    L += [md_table(pd.DataFrame(vrows), index=False), ""]
    # ---- scripted session
    mem = new_session()
    rows, checks = [], {}
    for i, msg in enumerate(SESSION, 1):
        r = run_agent(msg, mem)
        mi = r["memory_info"]
        rec = "; ".join(f"turn {x['turn']} (sim {x['score']:.2f})" for x in mi["recalled"]) or "-"
        rows.append({"turn": i, "user": msg, "answer": r["answer"], "tools called": ", ".join(r["tools_called"]) or "none",
                     "buffer tokens": mi["buffer_tokens"], "older turns dropped": mi["older_turns_dropped"],
                     "recalled turns": rec, "supplied by": supplier(r)})
        checks[i] = (r, mi)
    t3, t11, t12 = checks[3][0]["answer"], checks[11][0]["answer"], checks[12][0]["answer"]
    ok3 = "104" in t3 and "INR 100" in t3
    ok11 = "ORD000266" in t11 and "Aarav" in t11
    ok12 = "turn 6" in t12 and "mobile number" in t12
    maxbuf = max(c[1]["buffer_tokens"] for c in checks.values())
    first_drop = next((i for i, c in checks.items() if c[1]["older_turns_dropped"]), None)
    L += ["## 3. Scripted 12-turn session (one session)", "",
          md_table(pd.DataFrame(rows), index=False), "",
          "Checks (computed by the script):", "",
          f"* Turn 3 has no order ID and is answered from the remembered order with delay 104 and INR 100: **{ok3}**",
          f"* Turn 11 names ORD000266 and Aarav, answered from key facts after older turns were dropped from the buffer view "
          f"(dropped flag at turn 11 = {checks[11][1]['older_turns_dropped']}; first dropped at turn {first_drop}): **{ok11}**",
          f"* Turn 12 recalls the mobile-number question and names turn 6 from vector memory "
          f"(recalled: {checks[12][1]['recalled'][0]['turn'] if checks[12][1]['recalled'] else None}, similarity "
          f"{checks[12][1]['recalled'][0]['score'] if checks[12][1]['recalled'] else None}): **{ok12}**",
          f"* Largest buffer view over the session: {maxbuf} approximated tokens (limit {MAX_CONTEXT_TOKENS}): **{maxbuf <= MAX_CONTEXT_TOKENS}**", ""]
    # ---- scenarios
    srows, passed = [], 0
    for (msg, exp), note in zip(SCENARIOS, SCENARIO_NOTES):
        r = run_agent(msg, new_session())
        comp = tool_obs(r, "check_delay_compensation")
        if "delay" in exp:
            got = (comp or {}).get("delay_min"), (comp or {}).get("compensation_inr")
            ok = got == (exp["delay"], exp["inr"]) and (exp.get("policy") is None or (comp or {}).get("policy_id") == exp["policy"])
            expected = f"delay {exp['delay']}, INR {exp['inr']}" + (f", policy {exp['policy']}" if exp.get("policy") else "")
            result = f"delay {got[0]}, INR {got[1]}" + (f", policy {comp['policy_id']}" if comp and "policy_id" in comp else "")
        elif "only" in exp:
            ok = r["tools_called"] == exp["only"] and ("couldn't find" in r["answer"] or "valid order ID" in r["answer"])
            expected = "only get_order_details then polite refusal" if exp["only"] else "malformed ID rejected, no tool"
            result = f"tools {r['tools_called'] or 'none'}; {r['answer'][:60]}"
        else:
            ok = "search_policy" in r["tools_called"] and r["answer"].rstrip().endswith(f"[{exp['cite']}]")
            expected = "no order ID, search_policy used, P02 cited"
            result = f"tools {r['tools_called']}; answer ends {r['answer'][-6:]}"
        passed += ok
        srows.append({"#": len(srows) + 1, "message": msg + (f" ({note})" if note else ""), "tools called": ", ".join(r["tools_called"]) or "none",
                      "compensation INR": (comp or {}).get("compensation_inr", "-"), "expected": expected, "result": result, "matches": ok})
    L += ["## 4. Scenario evaluation (fresh session each)", "", md_table(pd.DataFrame(srows), index=False), "",
          f"**{passed}/8 scenarios match the expected result.**", "",
          "## 5. Single agent or several?", "",
          "1. One agent is enough here: every request is one short turn and the work is a fixed, small set of four tools.",
          "2. A single agent keeps one Memory and one trace, so the order ID mentioned in turn 2 is available in turn 3 without any hand-off.",
          "3. The rule table is explicit and testable; adding a second agent would add routing code and more places for context to be lost.",
          "4. Split into several agents when the tools or policies grow so large that one prompt cannot hold them, when parts need "
          "different permissions (for example only a payments agent may touch refunds), or when subtasks can run in parallel.",
          "5. A split would be: (a) a Triage agent (owns classify_ticket and validation) handing over category, order ID and the "
          "validated message; (b) an Order agent (get_order_details, check_delay_compensation, predict_refund_risk) handing over "
          "order facts, the INR amount and the risk flag; (c) a Policy agent (search_policy and the grounded answer) handing over "
          "the cited text; (d) a Supervisor that merges the three results and owns the shared Memory.",
          "6. The hand-offs would carry structured dictionaries (not free text) so that nothing is re-guessed, and any high-risk "
          "case would be passed to a human (P12) rather than to another agent.", ""]
    open("docs/agent_report.md", "w").write("\n".join(L) + "\n")
    json.dump({"scenarios_passed": passed, "turn3_ok": ok3, "turn11_ok": ok11, "turn12_ok": ok12, "max_buffer_tokens": maxbuf},
              open(os.path.join("data", "processed", "results_agent.json"), "w"), indent=2)
    print("scenarios", passed, "/8 | turn3", ok3, "turn11", ok11, "turn12", ok12, "max buffer", maxbuf)


if __name__ == "__main__":
    main()
