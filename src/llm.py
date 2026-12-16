"""Part D - prompt builder, deterministic mock LLM and answer()."""
import os
import re

# Minimum top-1 cosine score for the retrieved context to count as sufficient (this line is rewritten by src/rag.py).
MIN_SCORE = 0.219
NO_ANSWER = "No policy found for this question."
MAX_ANSWER_WORDS = 70

GOAL = ("You are the Swiggy Care Copilot. Answer the customer's question using ONLY the policy text and facts in the "
        "Context section.")
CONSTRAINT = ("Answer only from the Context. Cite the source tag (policy ID such as [P05], or [MEMORY]) at the end of the answer. "
              "If the Context does not contain the answer, say so plainly with exactly: No policy found for this question. "
              "Never invent rules, numbers or policy IDs. Keep the answer under 80 words.")
FORMAT = "One short paragraph of plain text, ending with the source tag in square brackets, for example: ... [P02]"
EXAMPLES = """Example 1 (answer with a citation)
Question: How long does a UPI refund take?
Context given: [P02] Refund Timelines. Wallet refunds are instant, UPI refunds take 2 to 3 business days, card refunds take 5 to 7 business days.
Answer: UPI refunds take 2 to 3 business days after the refund is approved. [P02]

Example 2 (refusal: no policy applies)
Question: What is the capital of Australia?
Context given: INSUFFICIENT: no retrieved context answers the question.
Answer: No policy found for this question."""
INSUFFICIENT = "INSUFFICIENT: no retrieved context answers the question."


def _flat(s):
    return " ".join(str(s).split())


def static_prompt_text():
    """The static (reusable) part of the prompt, saved as prompts/system_prompt.md."""
    return (f"# System prompt (static part)\n\n### Goal\n{GOAL}\n\n### Constraint\n{CONSTRAINT}\n\n### Format\n{FORMAT}\n\n"
            f"### Example\n{EXAMPLES}\n\n"
            "The per-request sections are filled in by `build_prompt`: `### Context` (retrieved chunks, one per line, "
            "each prefixed with its source tag), `### Key facts`, `### Recent conversation`, `### Recalled turns`, "
            "`### Question`.\n")


def build_prompt(query, chunks, history=None, key_facts=None, recalled=None, sufficient=True):
    """Return one prompt string with Goal, Context, Constraint, Format and Example sections.

    chunks: list of {"source": "P05" | "MEMORY" | ..., "text": "..."}; sufficient=False marks the context as insufficient.
    history: list of {"role","text"} turns (or a string); key_facts: dict; recalled: list of strings."""
    ctx = "\n".join(f"[{c['source']}] {_flat(c['text'])}" for c in chunks) if (sufficient and chunks) else INSUFFICIENT
    if isinstance(history, str):
        hist = history
    else:
        hist = "\n".join(f"{t['role']}: {_flat(t['text'])}" for t in (history or [])) or "(none)"
    facts = "; ".join(f"{k}: {v}" for k, v in (key_facts or {}).items()) or "(none)"
    rec = "\n".join(recalled or []) or "(none)"
    return (f"### Goal\n{GOAL}\n\n### Context\n{ctx}\n\n### Constraint\n{CONSTRAINT}\n\n### Format\n{FORMAT}\n\n"
            f"### Example\n{EXAMPLES}\n\n### Key facts\n{facts}\n\n### Recent conversation\n{hist}\n\n"
            f"### Recalled turns\n{rec}\n\n### Question\n{_flat(query)}\n")


def write_system_prompt(path=os.path.join("prompts", "system_prompt.md")):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(static_prompt_text())


def mock_llm(prompt):
    """Deterministic stand-in for an LLM (no network). Answers from the FIRST context chunk and ends with its source tag;
    returns exactly NO_ANSWER when the Context section is marked insufficient."""
    m = re.search(r"### Context\n(.*?)\n\n### ", prompt, re.S)
    ctx = m.group(1).strip() if m else ""
    if not ctx or ctx.startswith("INSUFFICIENT"):
        return NO_ANSWER
    first = ctx.splitlines()[0]
    t = re.match(r"\[([^\]]+)\]\s*(.*)", first)
    if not t:
        return NO_ANSWER
    tag, text = t.group(1), t.group(2).split()
    return " ".join(text[:MAX_ANSWER_WORDS]) + f" [{tag}]"


def answer_details(query, k=3, history=None):
    """Retrieve, decide sufficiency with MIN_SCORE, build the prompt and call mock_llm."""
    from src.rag import retrieve
    res = retrieve(query, k)
    ok = bool(res) and res[0]["score"] >= MIN_SCORE
    chunks = [{"source": r["chunk_id"], "text": r["text"]} for r in res]
    prompt = build_prompt(query, chunks, history, sufficient=ok)
    return {"answer": mock_llm(prompt), "top_score": res[0]["score"] if res else 0.0,
            "top_id": res[0]["chunk_id"] if res else None, "sufficient": ok, "prompt": prompt, "results": res}


def answer(query):
    """Answer a policy question from the handbook (string)."""
    return answer_details(query)["answer"]


if __name__ == "__main__":
    write_system_prompt()
    print("wrote prompts/system_prompt.md")
