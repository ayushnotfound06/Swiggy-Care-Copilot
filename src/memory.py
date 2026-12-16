"""Part E - conversation memory: buffer, key facts and vector memory."""
import re

from src.embeddings import embed
from src.rag import cosine_sim

MAX_CONTEXT_TOKENS = 150  # tokens approximated as whitespace-separated words

_NAME = re.compile(r"(?:\b[Ii] am|\b[Ii]'m|\b[Mm]y name is)\s+([A-Z][a-z]+)")
_CITY = re.compile(r"\bfrom\s+([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)")
_ORDER = re.compile(r"\bORD\d{6}\b", re.I)


def count_tokens(text):
    return len(str(text).split())


class Memory:
    """Three-part memory: conversation buffer, key facts dictionary and vector memory of user turns."""

    def __init__(self):
        self.buffer = []   # [{"role": "user"|"AI", "text": str}, ...] - every turn, never trimmed
        self.facts = {}    # name, city, last_order_id
        self.vectors = []  # [{"turn": int, "text": str, "vector": ndarray}, ...] - user turns only
        self.user_turns = 0

    # ---- key facts
    def update_facts(self, text):
        m = _NAME.search(text)
        if m:
            self.facts["name"] = m.group(1)
        m = _CITY.search(text)
        if m:
            self.facts["city"] = m.group(1)
        ids = _ORDER.findall(text)
        if ids:
            self.facts["last_order_id"] = ids[-1].upper()

    def get_fact(self, key, default=None):
        return self.facts.get(key, default)

    # ---- buffer + vector memory
    def next_turn_number(self):
        return self.user_turns + 1

    def add_turn(self, role, text):
        self.buffer.append({"role": role, "text": text})
        if role == "user":
            self.user_turns += 1
            if text.strip():
                self.vectors.append({"turn": self.user_turns, "text": text, "vector": embed([text])[0]})

    def recall(self, query, k=2):
        """The k most similar past user turns by cosine similarity: [{turn, text, score}], best first."""
        if not self.vectors or not query.strip():
            return []
        q = embed([query])[0]
        scored = [{"turn": v["turn"], "text": v["text"], "score": cosine_sim(q, v["vector"])} for v in self.vectors]
        scored.sort(key=lambda r: r["score"], reverse=True)
        return scored[:k]

    def history_for_prompt(self):
        """Most recent whole turns that fit in MAX_CONTEXT_TOKENS (older turns are hidden from the view only)."""
        view, used = [], 0
        for turn in reversed(self.buffer):
            n = count_tokens(turn["text"])
            if used + n > MAX_CONTEXT_TOKENS:
                break
            view.append(turn)
            used += n
        return list(reversed(view))

    def buffer_tokens(self, view=None):
        return sum(count_tokens(t["text"]) for t in (self.history_for_prompt() if view is None else view))
