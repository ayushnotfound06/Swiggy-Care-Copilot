# Agent report (Part E)

## 1. Architecture and rule table

`run_agent(message, session)` performs **Perceive** (raw text, order IDs by regular expression, ticket category from `classify_ticket`), **Reason** (validate, then choose tools with the rule table below; every step records a Thought), **Act** (call the tools) and **Observe** (tool results become Context chunks in `build_prompt`; `mock_llm` answers). Each trace entry has `thought`, `action`, `action_input`, `observation`. The table is the `RULES` list in `src/agent.py`.

| rule | condition (checked top to bottom) | action |
|---|---|---|
| R1 | message empty or whitespace only | refuse politely, no tool |
| R2 | message contains a malformed order ID (ORD + digits, but not exactly six digits) | refuse politely, no tool |
| R3 | asks to recall the customer's own details (name, which order) - 'remind me', 'what is my name' | answer from key facts (MEMORY), no tool |
| R4 | asks what the customer asked/said earlier - 'what did I ask earlier' | answer from vector-memory recall (MEMORY), no tool |
| R5 | customer only introduces themselves (name / city), no question | acknowledge from key facts (MEMORY), no tool |
| R6 | well-formed order ID in the message (any class), OR a remembered order ID when the message is about lateness/compensation (late, delay, wait, ETA, compensation, credit ...) | get_order_details; if error -> polite refusal and STOP; else check_delay_compensation + predict_refund_risk; plus search_policy when the message is a question |
| R7 | anything else (policy question, complaint without an order) | search_policy; refuse if top-1 score < MIN_SCORE |

The class label only decides the policy-question path (R7); any well-formed order ID triggers `get_order_details` and `check_delay_compensation` regardless of class (R6). Memory is read before the prompt is built: key facts, the buffer view (at most 150 approximated tokens) and the two most similar recalled turns are all put in the prompt.

## 2. Validation behaviour (polite refusals)

| case | message | tools called | answer |
|---|---|---|---|
| malformed order ID | 'Where is ORD00026?' | none | Sorry, "ORD00026" doesn't look like a valid order ID. Order IDs are ORD followed by exactly six digits (for example ORD000123). Please check it and send it again. |
| empty message | '   ' | none | Sorry, I didn't get any message. Please tell me what went wrong with your order or ask a care-policy question. |
| unknown order ID | 'ORD999999 never reached me' | ['get_order_details'] | Sorry, I couldn't find an order with ID ORD999999. Please check the ID and try again. |

## 3. Scripted 12-turn session (one session)

| turn | user | answer | tools called | buffer tokens | older turns dropped | recalled turns | supplied by |
|---|---|---|---|---|---|---|---|
| 1 | Hi, I am Aarav from Pune. | Nice to meet you, Aarav from Pune. I have noted your details. Tell me about an order or ask me a care-policy question. [MEMORY] | none | 0 | False | - | key facts (MEMORY) |
| 2 | My order ORD000266 was very late. | Order ORD000266 (Bengaluru, UPI): promised 30 min, delivered in 134 min, delay 104 min. Late-delivery compensation under P01: INR 100. Refund-risk score 0.82 is at or above the review threshold, so a person reviews it before any automatic rejection (P12). [P01] | get_order_details, check_delay_compensation, predict_refund_risk | 30 | False | turn 1 (sim 0.15) | tools: get_order_details, check_delay_compensation, predict_refund_risk (order id from key facts) |
| 3 | Will I get any compensation for it? | Order ORD000266 (Bengaluru, UPI): promised 30 min, delivered in 134 min, delay 104 min. Late-delivery compensation under P01: INR 100. Refund-risk score 0.82 is at or above the review threshold, so a person reviews it before any automatic rejection (P12). [P01] | get_order_details, check_delay_compensation, predict_refund_risk, search_policy | 77 | False | turn 2 (sim 0.12); turn 1 (sim 0.09) | tools: get_order_details, check_delay_compensation, predict_refund_risk, search_policy (order id from key facts) |
| 4 | Also what is the refund timeline for UPI? | Refund Timelines. Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | search_policy | 125 | False | turn 2 (sim 0.25); turn 3 (sim 0.20) | tool: search_policy (policy retrieval) |
| 5 | Can I use two promo codes next time? | Promo Codes and Discounts. Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] | search_policy | 150 | True | turn 2 (sim 0.24); turn 3 (sim 0.15) | tool: search_policy (policy retrieval) |
| 6 | How do I change my registered mobile number? | Account and Mobile Number Changes. The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] | search_policy | 142 | True | turn 5 (sim 0.22); turn 1 (sim 0.13) | tool: search_policy (policy retrieval) |
| 7 | Do Gold members get free delivery? | Gold Membership Benefits. Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] | search_policy | 141 | True | turn 2 (sim 0.19); turn 3 (sim 0.18) | tool: search_policy (policy retrieval) |
| 8 | The app freezes on the cart page. | App Problems. For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] | search_policy | 127 | True | turn 2 (sim 0.19); turn 7 (sim 0.13) | tool: search_policy (policy retrieval) |
| 9 | What is the cancellation fee after the restaurant accepts? | Order Cancellation. An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] | search_policy | 131 | True | turn 4 (sim 0.28); turn 3 (sim 0.26) | tool: search_policy (policy retrieval) |
| 10 | Is Cash on Delivery allowed for a 2500 rupee order? | Cash on Delivery Rules. Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] | search_policy | 138 | True | turn 7 (sim 0.40); turn 5 (sim 0.22) | tool: search_policy (policy retrieval) |
| 11 | Remind me which order I complained about and what is my name? | Your name is Aarav. The last order you mentioned is ORD000266. [MEMORY] | none | 142 | True | turn 2 (sim 0.50); turn 5 (sim 0.18) | key facts (MEMORY) |
| 12 | What did I ask earlier about changing my number? | Earlier, in turn 6, you asked: "How do I change my registered mobile number?" (recalled with similarity 0.64). [MEMORY] | none | 123 | True | turn 6 (sim 0.64); turn 11 (sim 0.25) | vector memory recall (MEMORY) |

Checks (computed by the script):

* Turn 3 has no order ID and is answered from the remembered order with delay 104 and INR 100: **True**
* Turn 11 names ORD000266 and Aarav, answered from key facts after older turns were dropped from the buffer view (dropped flag at turn 11 = True; first dropped at turn 5): **True**
* Turn 12 recalls the mobile-number question and names turn 6 from vector memory (recalled: 6, similarity 0.642): **True**
* Largest buffer view over the session: 150 approximated tokens (limit 150): **True**

## 4. Scenario evaluation (fresh session each)

| # | message | tools called | compensation INR | expected | result | matches |
|---|---|---|---|---|---|---|
| 1 | ORD000266 was delivered so late, what do I get? (promised 30, actual 134) | get_order_details, check_delay_compensation, predict_refund_risk, search_policy | 100 | delay 104, INR 100, policy P01 | delay 104, INR 100, policy P01 | True |
| 2 | Order ORD000047 arrived late (promised 41, actual 99) | get_order_details, check_delay_compensation, predict_refund_risk | 50 | delay 58, INR 50, policy P01 | delay 58, INR 50, policy P01 | True |
| 3 | ORD000009 reached after a long wait (promised 37, actual 67) | get_order_details, check_delay_compensation, predict_refund_risk | 50 | delay 30, INR 50, policy P01 | delay 30, INR 50, policy P01 | True |
| 4 | ORD000001 was a bit late (promised 31, actual 60) | get_order_details, check_delay_compensation, predict_refund_risk | 0 | delay 29, INR 0 | delay 29, INR 0, policy P01 | True |
| 5 | ORD000002 was fine, just checking the status (promised 29, actual 37) | get_order_details, check_delay_compensation, predict_refund_risk | 0 | delay 8, INR 0 | delay 8, INR 0, policy P01 | True |
| 6 | ORD999999 never reached me | get_order_details | - | only get_order_details then polite refusal | tools ['get_order_details']; Sorry, I couldn't find an order with ID ORD999999. Please ch | True |
| 7 | Where is ORD00026? | none | - | malformed ID rejected, no tool | tools none; Sorry, "ORD00026" doesn't look like a valid order ID. Order  | True |
| 8 | How long does a card refund take? | search_policy | - | no order ID, search_policy used, P02 cited | tools ['search_policy']; answer ends  [P02] | True |

**8/8 scenarios match the expected result.**

## 5. Single agent or several?

1. One agent is enough here: every request is one short turn and the work is a fixed, small set of four tools.
2. A single agent keeps one Memory and one trace, so the order ID mentioned in turn 2 is available in turn 3 without any hand-off.
3. The rule table is explicit and testable; adding a second agent would add routing code and more places for context to be lost.
4. Split into several agents when the tools or policies grow so large that one prompt cannot hold them, when parts need different permissions (for example only a payments agent may touch refunds), or when subtasks can run in parallel.
5. A split would be: (a) a Triage agent (owns classify_ticket and validation) handing over category, order ID and the validated message; (b) an Order agent (get_order_details, check_delay_compensation, predict_refund_risk) handing over order facts, the INR amount and the risk flag; (c) a Policy agent (search_policy and the grounded answer) handing over the cited text; (d) a Supervisor that merges the three results and owns the shared Memory.
6. The hand-offs would carry structured dictionaries (not free text) so that nothing is re-guessed, and any high-risk case would be passed to a human (P12) rather than to another agent.

