"""Part D - chunking, embeddings, cosine similarity, retrieval and retrieval evaluation.

Run:  python -m src.rag      (writes docs/rag_report.md, data/processed/policy_store.jsonl,
                              and sets MIN_SCORE in src/llm.py)
"""
import importlib
import json
import math
import os
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

from src.data import md_table
from src.embeddings import embed

POLICIES_MD = os.path.join("data", "raw", "policies.md")
STORE_PATH = os.path.join("data", "processed", "policy_store.jsonl")
RESULTS_JSON = os.path.join("data", "processed", "results_rag.json")
_HEADER = re.compile(r"^## (P\d{2}) - (.+)$", re.M)

QUESTIONS = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]
OUT_OF_SCOPE = ["What is the capital of Australia?", "Recommend a good laptop under 60000 rupees",
                "How do I invest in mutual funds?"]


def read_policies(path=POLICIES_MD):
    with open(path, encoding="utf-8") as f:
        return f.read()


def chunk_sections(text=None):
    """One chunk per policy section (P01..P12). Keeps the policy ID, title, text and character span."""
    text = read_policies() if text is None else text
    heads = list(_HEADER.finditer(text))
    chunks = []
    for i, h in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        body = " ".join(text[h.end():end].split())
        chunks.append({"chunk_id": h.group(1), "title": h.group(2), "text": f"{h.group(2)}. {body}",
                       "start": h.start(), "end": end})
    return chunks


def chunk_fixed(text=None, size=200):
    """Cut the whole handbook into consecutive chunks of `size` characters (no regard for words or sentences)."""
    text = read_policies() if text is None else text
    return [{"chunk_id": f"F{i // size + 1:02d}", "text": text[i:i + size], "start": i, "end": min(i + size, len(text))}
            for i in range(0, len(text), size)]


def cosine_sim(a, b):
    """Cosine similarity from the dot product and the vector magnitudes."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    na, nb = math.sqrt(float(np.dot(a, a))), math.sqrt(float(np.dot(b, b)))
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def verify_cosine(matrix, n_pairs=20, seed=42):
    """Largest absolute difference between cosine_sim and sklearn over n_pairs random vector pairs."""
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n_pairs):
        i, j = rng.choice(len(matrix), 2, replace=False)
        mine = cosine_sim(matrix[i], matrix[j])
        lib = float(cosine_similarity(matrix[i:i + 1], matrix[j:j + 1])[0, 0])
        worst = max(worst, abs(mine - lib))
    return worst


# ----------------------------------------------------------------------- store
def build_store(path=STORE_PATH):
    """Embed the 12 section chunks and persist {chunk_id, text, vector} lines to a plain .jsonl file."""
    chunks = chunk_sections()
    vecs = embed([c["text"] for c in chunks])
    assert vecs.shape[1] == 384
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for c, v in zip(chunks, vecs):
            f.write(json.dumps({"chunk_id": c["chunk_id"], "text": c["text"], "vector": [float(x) for x in v]}) + "\n")
    return path


_STORE_CACHE = {}


def load_store(path=STORE_PATH):
    if path not in _STORE_CACHE:
        if not os.path.exists(path):
            build_store(path)
        with open(path, encoding="utf-8") as f:
            _STORE_CACHE[path] = [json.loads(line) for line in f]
    return _STORE_CACHE[path]


def retrieve(query, k=3, store=None):
    """Top-k chunks for a query by cosine similarity: list of {chunk_id, text, score}, best first."""
    if store is None or isinstance(store, str):
        store = load_store(store or STORE_PATH)
    q = embed([query])[0]
    scored = [{"chunk_id": e["chunk_id"], "text": e["text"], "score": cosine_sim(q, e["vector"])} for e in store]
    scored.sort(key=lambda r: r["score"], reverse=True)
    return scored[:k]


# ------------------------------------------------------------- keyword baseline
STOP = set(ENGLISH_STOP_WORDS)


def _words(s):
    return re.findall(r"[a-z]+", s.lower())


def keyword_top(query, chunks, k=3):
    """Score = number of distinct query words (stop words removed) that occur in the chunk. Ties keep policy order."""
    qw = {w for w in _words(query) if w not in STOP}
    scored = [(len(qw & set(_words(c["text"]))), i) for i, c in enumerate(chunks)]
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [(chunks[i]["chunk_id"], s) for s, i in scored[:k]]


def overlap(a, b):
    return a["start"] < b["end"] and b["start"] < a["end"]


def main():
    import src.llm as llm
    text = read_policies()
    secs, fixed = chunk_sections(text), chunk_fixed(text)
    assert len(secs) == 12
    sec_vecs = embed([c["text"] for c in secs])
    fix_vecs = embed([c["text"].replace("\n", " ") for c in fixed])
    assert sec_vecs.shape[1] == 384 and fix_vecs.shape[1] == 384
    d1, d2 = verify_cosine(sec_vecs), verify_cosine(fix_vecs)
    build_store()
    L = ["# RAG report (Part D)", "", "## 1. Chunking", "",
         f"* Section chunker: **{len(secs)}** chunks (one per policy, P01-P12, policy ID kept).",
         f"* Fixed-size chunker (200 characters): **{len(fixed)}** chunks over the {len(text)}-character handbook.", "",
         "Three fixed-size chunks that begin or end in the middle of a word or sentence:", ""]
    bad = []
    for c in fixed:
        starts_mid = c["start"] > 0 and text[c["start"] - 1].isalnum() and text[c["start"]].isalnum()
        ends_mid = c["end"] < len(text) and text[c["end"] - 1].isalnum() and text[c["end"]].isalnum()
        if starts_mid or ends_mid:
            bad.append((c, "starts mid-word" if starts_mid else "ends mid-word"))
    for c, why in bad[:3]:
        L.append(f"* `{c['chunk_id']}` ({why}): `{c['text']!r}`")
    L += ["", "Cutting inside a word or between a rule and its number (for example '60 seconds' or '2 to 3 business days') "
          "leaves a fragment whose meaning is incomplete or, worse, changed: a chunk that ends in 'refund' without "
          "its timeline, or begins mid-sentence without knowing which policy it belongs to, gets a vague embedding and can "
          "be retrieved for the wrong question. Section chunks keep each rule complete.", "",
          "## 2. Embeddings and cosine similarity", "",
          "Both chunk sets are embedded with `all-MiniLM-L6-v2`; both matrices have 384 columns (asserted). "
          "`cosine_sim(a, b)` is implemented with the dot product and vector magnitudes and compared with "
          "`sklearn.metrics.pairwise.cosine_similarity` on 20 random vector pairs per matrix:", "",
          f"* section chunks: largest absolute difference = {d1:.2e}",
          f"* fixed chunks: largest absolute difference = {d2:.2e}",
          f"* both within 1e-6: **{max(d1, d2) < 1e-6}**", "",
          "## 3. Store and retrieve", "",
          f"The 12 section chunks are stored in `data/processed/policy_store.jsonl` (one JSON line per chunk with `chunk_id`, "
          "`text`, `vector`). `retrieve(query, k=3, store=...)` embeds the query with the same model, scores every chunk with "
          "`cosine_sim` and returns the top k sorted by descending score.", ""]
    # ---- 4. evaluation
    store = load_store()
    rows, hits = [], {m: [0, 0] for m in ["section", "fixed", "keyword"]}
    notes_kw, notes_sem = [], []
    for n, (q, gold) in enumerate(QUESTIONS, 1):
        gsec = next(c for c in secs if c["chunk_id"] == gold)
        qv = embed([q])[0]
        sr = sorted(((cosine_sim(qv, v), c) for c, v in zip(secs, sec_vecs)), key=lambda t: -t[0])
        fr = sorted(((cosine_sim(qv, v), c) for c, v in zip(fixed, fix_vecs)), key=lambda t: -t[0])
        kw = keyword_top(q, secs, 3)
        s_ids = [c["chunk_id"] for _, c in sr[:3]]
        f_hit = [overlap(c, gsec) for _, c in fr[:3]]
        k_ids = [i for i, _ in kw]
        for m, h1, h3 in [("section", s_ids[0] == gold, gold in s_ids), ("fixed", f_hit[0], any(f_hit)),
                          ("keyword", k_ids[0] == gold, gold in k_ids)]:
            hits[m][0] += int(h1); hits[m][1] += int(h3)
        f_top = fr[0][1]
        f_pol = [c["chunk_id"] for c in secs if overlap(f_top, c)]
        rows.append({"#": n, "question": q, "correct": gold, "section top-1": f"{s_ids[0]} ({sr[0][0]:.3f})",
                     "fixed top-1": f"{f_top['chunk_id']} (in {'/'.join(f_pol)}, {fr[0][0]:.3f})",
                     "keyword top-1": f"{k_ids[0]} ({kw[0][1]} words)"})
        qw = {w for w in _words(q) if w not in STOP}
        if k_ids[0] != gold and s_ids[0] == gold:
            gw = set(_words(gsec["text"]))
            wrong = next(c for c in secs if c["chunk_id"] == k_ids[0])
            notes_kw.append(f"* Q{n}: query words {sorted(qw - gw)} never appear in {gold}; the keyword baseline matched "
                            f"{sorted(qw & set(_words(wrong['text'])))} in {k_ids[0]} instead - a vocabulary gap "
                            "(the question paraphrases the policy's wording).")
        if s_ids[0] != gold:
            wrong = next(c for c in secs if c["chunk_id"] == s_ids[0])
            rank = s_ids.index(gold) + 1 if gold in s_ids else ">3"
            notes_sem.append(f"* Q{n}: semantic top-1 was {s_ids[0]} (correct policy {gold} ranked {rank}); likely reason: "
                             f"shared wording with {s_ids[0]} ({sorted(qw & set(_words(wrong['text'])))}) "
                             "or a short, under-specified question.")
    pct = lambda x: f"{x}/12 ({x / 12 * 100:.1f}%)"
    L += ["## 4. Retrieval evaluation (12 labelled questions)", "",
          "Fixed-size chunks count as correct when they overlap the correct policy section's text. The keyword baseline "
          "scores section chunks by the number of distinct query words (stop words removed) they contain; ties are broken by "
          "policy order.", "",
          md_table(pd.DataFrame([{"method": {"section": "Section chunks + embeddings", "fixed": "Fixed 200-char chunks + embeddings",
                                             "keyword": "Keyword baseline (section chunks)"}[m],
                                  "hit@1": pct(h[0]), "hit@3": pct(h[1])} for m, h in hits.items()]), index=False), "",
          "Top-1 result per question:", "", md_table(pd.DataFrame(rows), index=False), "",
          "**Keyword fails, semantic succeeds:**", "", "\n".join(notes_kw) or "None.", "",
          "**Semantic retrieval fails:**", "", "\n".join(notes_sem) or "None - semantic top-1 was correct for all 12.", ""]
    # ---- 6. hallucination check + MIN_SCORE
    in_top = [retrieve(q, 3, store)[0] for q, _ in QUESTIONS]
    out_top = [retrieve(q, 3, store)[0] for q in OUT_OF_SCOPE]
    ins = [r["score"] for r in in_top]; outs = [r["score"] for r in out_top]
    cands = sorted(set(ins + outs))
    mids = [(a + b) / 2 for a, b in zip(cands, cands[1:])]
    def quality(t):
        return sum(s >= t for s in ins) + sum(s < t for s in outs)
    best_q = max(quality(t) for t in mids)
    best = [t for t in mids if quality(t) == best_q]
    # among equally good thresholds take the one in the widest gap (largest margin)
    def margin(t):
        below = max([s for s in ins + outs if s < t]); above = min([s for s in ins + outs if s >= t])
        return above - below
    min_score = round(max(best, key=margin), 3)
    src = open("src/llm.py").read()
    src = re.sub(r"^MIN_SCORE = .*$", f"MIN_SCORE = {min_score}", src, flags=re.M)
    open("src/llm.py", "w").write(src)
    importlib.reload(llm)
    rows2, ok_in, refused_in, ok_out = [], 0, 0, 0
    for (q, gold), r in zip(QUESTIONS, in_top):
        a = llm.answer(q)
        good = a.rstrip().endswith(f"[{gold}]")
        ok_in += good; refused_in += a == llm.NO_ANSWER
        rows2.append({"question": q, "in scope": "yes", "top-1": r["chunk_id"], "top-1 score": r["score"], "answer ends with": a[-6:] if a != llm.NO_ANSWER else "REFUSED",
                      "correct": good})
    for q, r in zip(OUT_OF_SCOPE, out_top):
        a = llm.answer(q)
        good = a == llm.NO_ANSWER
        ok_out += good
        rows2.append({"question": q, "in scope": "no", "top-1": r["chunk_id"], "top-1 score": r["score"],
                      "answer ends with": a if good else a[-6:], "correct": good})
    L += ["## 5-6. Prompt, mock LLM and hallucination check", "",
          "`build_prompt` (src/llm.py) returns Goal, Context, Constraint, Format and Example sections (plus history/question); "
          "its static part is saved in `prompts/system_prompt.md`. `mock_llm` is a deterministic string function (no network) "
          "that answers from the first context chunk and ends with its source tag, or returns exactly "
          f"`{llm.NO_ANSWER}` when the context is marked insufficient.", "",
          md_table(pd.DataFrame(rows2), index=False, floatfmt="{:.3f}"), "",
          f"**MIN_SCORE = {min_score}.** Evidence: the lowest top-1 cosine among the 12 in-scope questions is {min(ins):.3f}; the "
          f"highest top-1 cosine among the 3 out-of-scope questions is {max(outs):.3f}. "
          + ("The two ranges do not overlap, so the threshold is the midpoint of the gap between them. " if min(ins) > max(outs) else
             "The two ranges overlap, so no threshold separates them perfectly; the threshold maximises the number of correct "
             "accept/refuse decisions on these 15 questions (widest margin among ties). ") +
          "It was chosen on these same 15 questions, so it is optimistic for unseen questions (a stated limitation).", "",
          f"* In-scope questions answered with the correct policy ID: **{ok_in}/12**.",
          f"* In-scope questions wrongly refused by MIN_SCORE: **{refused_in}/12**.",
          f"* Out-of-scope questions correctly refused: **{ok_out}/3**.", "",
          "## 7. RAG versus fine-tuning", "",
          "1. A care handbook changes often: the 30-minute and 60-minute delay limits or the INR credit amounts can be edited next week.",
          "2. With retrieval, an edit to `policies.md` plus re-embedding 12 chunks (seconds, no training) updates every answer.",
          "3. Fine-tuning would bake the old numbers into the weights; every change would need new training data, a training run, "
          "evaluation and redeployment, and stale facts could linger.",
          "4. Retrieval also gives provenance: the answer cites the policy ID, so a care manager can check it, and the system can "
          "refuse when nothing matches instead of guessing.",
          "5. Fine-tuned models hallucinate fluent but wrong thresholds; a grounded prompt restricts the model to the quoted context.",
          "6. Retrieval costs a little latency per question and depends on chunk quality (see the mid-word chunk examples).",
          "7. A trained model is the better tool for **refund-risk prediction (Part B)**: it must learn a statistical pattern from "
          "thousands of past orders (delay, rating, basket size) that is not written in any document, so there is nothing to retrieve.", ""]
    open("docs/rag_report.md", "w").write("\n".join(L) + "\n")
    res = {"hit1_section": hits["section"][0], "hit3_section": hits["section"][1], "hit1_fixed": hits["fixed"][0],
           "hit3_fixed": hits["fixed"][1], "hit1_keyword": hits["keyword"][0], "hit3_keyword": hits["keyword"][1],
           "min_score": min_score, "in_scope_correct": int(ok_in), "out_scope_refused": int(ok_out), "wrongly_refused": int(refused_in)}
    json.dump(res, open(RESULTS_JSON, "w"), indent=2)
    print(res)


if __name__ == "__main__":
    from src.rag import main as _m
    _m()
