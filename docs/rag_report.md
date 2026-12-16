# RAG report (Part D)

## 1. Chunking

* Section chunker: **12** chunks (one per policy, P01-P12, policy ID kept).
* Fixed-size chunker (200 characters): **15** chunks over the 2964-character handbook.

Three fixed-size chunks that begin or end in the middle of a word or sentence:

* `F02` (ends mid-word): `'more after the\npromised ETA, the credit is 100 INR. Credits are added automatically within 24\nhours and do not need a request.\n## P02 - Refund Timelines\nApproved refunds go back to the original paymen'`
* `F03` (starts mid-word): `'t method. Wallet refunds are\ninstant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7\nbusiness days. Refund timelines start when the refund is approved, not when the\norder was plac'`
* `F04` (starts mid-word): `'ed.\n## P03 - Missing or Wrong Items\nA missing or incorrect item must be reported within 2 hours of delivery. Care will\neither refund the value of the affected item or arrange a replacement delivery,\nw'`

Cutting inside a word or between a rule and its number (for example '60 seconds' or '2 to 3 business days') leaves a fragment whose meaning is incomplete or, worse, changed: a chunk that ends in 'refund' without its timeline, or begins mid-sentence without knowing which policy it belongs to, gets a vague embedding and can be retrieved for the wrong question. Section chunks keep each rule complete.

## 2. Embeddings and cosine similarity

Both chunk sets are embedded with `all-MiniLM-L6-v2`; both matrices have 384 columns (asserted). `cosine_sim(a, b)` is implemented with the dot product and vector magnitudes and compared with `sklearn.metrics.pairwise.cosine_similarity` on 20 random vector pairs per matrix:

* section chunks: largest absolute difference = 4.66e-08
* fixed chunks: largest absolute difference = 6.69e-08
* both within 1e-6: **True**

## 3. Store and retrieve

The 12 section chunks are stored in `data/processed/policy_store.jsonl` (one JSON line per chunk with `chunk_id`, `text`, `vector`). `retrieve(query, k=3, store=...)` embeds the query with the same model, scores every chunk with `cosine_sim` and returns the top k sorted by descending score.

## 4. Retrieval evaluation (12 labelled questions)

Fixed-size chunks count as correct when they overlap the correct policy section's text. The keyword baseline scores section chunks by the number of distinct query words (stop words removed) they contain; ties are broken by policy order.

| method | hit@1 | hit@3 |
|---|---|---|
| Section chunks + embeddings | 10/12 (83.3%) | 11/12 (91.7%) |
| Fixed 200-char chunks + embeddings | 9/12 (75.0%) | 12/12 (100.0%) |
| Keyword baseline (section chunks) | 5/12 (41.7%) | 8/12 (66.7%) |

Top-1 result per question:

| # | question | correct | section top-1 | fixed top-1 | keyword top-1 |
|---|---|---|---|---|---|
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 (0.433) | F05 (in P03/P04, 0.416) | P04 (2 words) |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P02 (0.539) | F07 (in P05/P06, 0.495) | P05 (1 words) |
| 3 | They forgot to include my raita | P03 | P03 (0.305) | F04 (in P02/P03, 0.303) | P01 (0 words) |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | P04 (0.273) | F05 (in P03/P04, 0.261) | P04 (1 words) |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P05 (0.545) | F06 (in P04/P05, 0.456) | P02 (2 words) |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P06 (0.576) | F08 (in P06/P07, 0.462) | P01 (1 words) |
| 7 | I changed my mind right after placing the order, any charge? | P07 | P07 (0.395) | F09 (in P07, 0.426) | P07 (3 words) |
| 8 | Can I use two coupons together? | P08 | P08 (0.497) | F10 (in P07/P08, 0.388) | P01 (0 words) |
| 9 | I got a new SIM and need to update my registered number | P09 | P09 (0.521) | F11 (in P08/P09, 0.459) | P09 (2 words) |
| 10 | The app freezes whenever I open the cart | P10 | P10 (0.595) | F12 (in P09/P10, 0.361) | P10 (1 words) |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | P11 (0.704) | F13 (in P10/P11, 0.523) | P11 (4 words) |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 (0.320) | F04 (in P02/P03, 0.331) | P02 (1 words) |

**Keyword fails, semantic succeeds:**

* Q2: query words ['account', 'bank', 'cancelling', 'long', 'money'] never appear in P02; the keyword baseline matched ['money'] in P05 instead - a vocabulary gap (the question paraphrases the policy's wording).
* Q3: query words ['forgot', 'include', 'raita'] never appear in P03; the keyword baseline matched [] in P01 instead - a vocabulary gap (the question paraphrases the policy's wording).
* Q5: query words ['debited', 'did', 'upi'] never appear in P05; the keyword baseline matched ['order', 'upi'] in P02 instead - a vocabulary gap (the question paraphrases the policy's wording).
* Q6: query words ['order', 'pay', 'rupee'] never appear in P06; the keyword baseline matched ['order'] in P01 instead - a vocabulary gap (the question paraphrases the policy's wording).
* Q8: query words ['coupons', 'use'] never appear in P08; the keyword baseline matched [] in P01 instead - a vocabulary gap (the question paraphrases the policy's wording).

**Semantic retrieval fails:**

* Q1: semantic top-1 was P04 (correct policy P01 ranked 2); likely reason: shared wording with P04 (['food', 'hour']) or a short, under-specified question.
* Q12: semantic top-1 was P03 (correct policy P12 ranked >3); likely reason: shared wording with P03 ([]) or a short, under-specified question.

## 5-6. Prompt, mock LLM and hallucination check

`build_prompt` (src/llm.py) returns Goal, Context, Constraint, Format and Example sections (plus history/question); its static part is saved in `prompts/system_prompt.md`. `mock_llm` is a deterministic string function (no network) that answers from the first context chunk and ends with its source tag, or returns exactly `No policy found for this question.` when the context is marked insufficient.

| question | in scope | top-1 | top-1 score | answer ends with | correct |
|---|---|---|---|---|---|
| My food reached after an hour, do I get anything for the wait? | yes | P04 | 0.433 |  [P04] | False |
| How long until the money is back in my bank account after cancelling? | yes | P02 | 0.539 |  [P02] | True |
| They forgot to include my raita | yes | P03 | 0.305 |  [P03] | True |
| The biryani was stone cold and soggy when it arrived | yes | P04 | 0.273 |  [P04] | True |
| Amount debited from my UPI but the order did not go through | yes | P05 | 0.545 |  [P05] | True |
| Can I pay by cash for a 3000 rupee order? | yes | P06 | 0.576 |  [P06] | True |
| I changed my mind right after placing the order, any charge? | yes | P07 | 0.395 |  [P07] | True |
| Can I use two coupons together? | yes | P08 | 0.497 |  [P08] | True |
| I got a new SIM and need to update my registered number | yes | P09 | 0.521 |  [P09] | True |
| The app freezes whenever I open the cart | yes | P10 | 0.595 |  [P10] | True |
| Do Gold members pay delivery fee on small orders? | yes | P11 | 0.704 |  [P11] | True |
| Nobody solved my issue for three days, who do I talk to? | yes | P03 | 0.320 |  [P03] | False |
| What is the capital of Australia? | no | P11 | 0.004 | No policy found for this question. | True |
| Recommend a good laptop under 60000 rupees | no | P10 | 0.164 | No policy found for this question. | True |
| How do I invest in mutual funds? | no | P02 | 0.044 | No policy found for this question. | True |

**MIN_SCORE = 0.219.** Evidence: the lowest top-1 cosine among the 12 in-scope questions is 0.273; the highest top-1 cosine among the 3 out-of-scope questions is 0.164. The two ranges do not overlap, so the threshold is the midpoint of the gap between them. It was chosen on these same 15 questions, so it is optimistic for unseen questions (a stated limitation).

* In-scope questions answered with the correct policy ID: **10/12**.
* In-scope questions wrongly refused by MIN_SCORE: **0/12**.
* Out-of-scope questions correctly refused: **3/3**.

## 7. RAG versus fine-tuning

1. A care handbook changes often: the 30-minute and 60-minute delay limits or the INR credit amounts can be edited next week.
2. With retrieval, an edit to `policies.md` plus re-embedding 12 chunks (seconds, no training) updates every answer.
3. Fine-tuning would bake the old numbers into the weights; every change would need new training data, a training run, evaluation and redeployment, and stale facts could linger.
4. Retrieval also gives provenance: the answer cites the policy ID, so a care manager can check it, and the system can refuse when nothing matches instead of guessing.
5. Fine-tuned models hallucinate fluent but wrong thresholds; a grounded prompt restricts the model to the quoted context.
6. Retrieval costs a little latency per question and depends on chunk quality (see the mid-word chunk examples).
7. A trained model is the better tool for **refund-risk prediction (Part B)**: it must learn a statistical pattern from thousands of past orders (delay, rating, basket size) that is not written in any document, so there is nothing to retrieve.

