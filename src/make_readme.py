"""Fill the generated blocks of README.md (versions and results table) from the committed results files.

Run:  python -m src.make_readme
"""
import json
import os
import platform
from importlib import metadata

P = os.path.join("data", "processed")
PKGS = ["numpy", "pandas", "scikit-learn", "scipy", "joblib", "xgboost", "torch", "sentence-transformers", "fastapi",
        "uvicorn", "pydantic", "requests"]


def load(name):
    p = os.path.join(P, name)
    return json.load(open(p)) if os.path.exists(p) else {}


def replace(text, tag, body):
    a, b = f"<!-- {tag}:START -->", f"<!-- {tag}:END -->"
    i, j = text.index(a) + len(a), text.index(b)
    return text[:i] + "\n" + body + "\n" + text[j:]


def main():
    m, t, r, a = load("results_model.json"), load("results_text.json"), load("results_rag.json"), load("results_agent.json")
    f = lambda d, k, fmt="{:.3f}": fmt.format(d[k]) if k in d else "not generated yet"
    rows = ["| Part | Item | Value |", "|---|---|---|",
            f"| B | Champion | {m.get('champion', 'not generated yet')} (RISK_THRESHOLD = {m.get('risk_threshold', 'n/a')}) |",
            f"| B | Test ROC AUC / F1 at 0.5 | {f(m, 'v2_roc_auc')} / {f(m, 'v2_f1_at_0.5')} |",
            f"| B | Precision / recall / F1 at RISK_THRESHOLD | {f(m, 'v2_precision_at_thr')} / {f(m, 'v2_recall_at_thr')} / {f(m, 'v2_f1_at_thr')} |",
            f"| C | TF-IDF + LR macro-F1 | {f(t, 'tfidf_macro_f1', '{:.4f}')} |",
            f"| C | Embeddings + MLP macro-F1 | {f(t, 'mlp_macro_f1', '{:.4f}')} |",
            f"| C | Routing classifier chosen | {t.get('chosen', 'not generated yet')} |",
            f"| D | Section chunks hit@1 / hit@3 | {r.get('hit1_section', 'n/a')}/12 / {r.get('hit3_section', 'n/a')}/12 |",
            f"| D | Fixed chunks hit@1 / hit@3 | {r.get('hit1_fixed', 'n/a')}/12 / {r.get('hit3_fixed', 'n/a')}/12 |",
            f"| D | Keyword baseline hit@1 / hit@3 | {r.get('hit1_keyword', 'n/a')}/12 / {r.get('hit3_keyword', 'n/a')}/12 |",
            f"| D | MIN_SCORE; out-of-scope refused | {r.get('min_score', 'n/a')}; {r.get('out_scope_refused', 'n/a')}/3 |",
            f"| E | Scenarios matching expected | {a.get('scenarios_passed', 'n/a')}/8 |"]
    fair = m.get("fairness")
    if fair:
        rows.append(f"| B | Fairness (Metro vs Tier-2) share flagged | {fair[0]['share predicted risky']:.3f} vs {fair[1]['share predicted risky']:.3f} |")
    ver = [f"* Python {platform.python_version()}"]
    for p in PKGS:
        try:
            ver.append(f"* {p} {metadata.version(p)}")
        except metadata.PackageNotFoundError:
            pass
    text = open("README.md").read()
    text = replace(text, "RESULTS", "\n".join(rows))
    text = replace(text, "VERSIONS", "\n".join(ver))
    open("README.md", "w").write(text)
    print("README.md updated")


if __name__ == "__main__":
    main()
