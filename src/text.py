"""Part C - ticket text cleaning, TF-IDF, two classifiers and classify_ticket().

Run:  python -m src.text      (writes docs/text_report.md and the ticket models in models/)
"""
import json
import math
import os
import re
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data import md_table, read_tickets

SEED = 42
TFIDF_MODEL = os.path.join("models", "ticket_tfidf_v1.pkl")
MLP_MODEL = os.path.join("models", "ticket_mlp_v1.pt")
LABELS_JSON = os.path.join("models", "ticket_labels.json")
ROUTER_JSON = os.path.join("models", "ticket_router.json")
RESULTS_JSON = os.path.join("data", "processed", "results_text.json")

# ------------------------------------------------------------------ cleaning
_URL = re.compile(r"(https?://\S+|www\.\S+)")
_ORDER_REF = re.compile(r"\border\s*#\s*ord\d+")
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#\w+")
_NON_LETTER = re.compile(r"[^a-z\s]")
# negations are kept: "has NOT arrived" and "not confirmed" are what separate late/payment tickets
KEEP_WORDS = {"not", "no", "nor", "never", "cannot"}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - KEEP_WORDS


def clean_text(s):
    """lowercase -> remove URLs, mentions, order references (before hashtags) and hashtags ->
    remove punctuation and digits -> tokenise. Returns a list of word tokens."""
    s = str(s).lower()
    s = _URL.sub(" ", s)
    s = _MENTION.sub(" ", s)
    s = _ORDER_REF.sub(" ", s)
    s = _HASHTAG.sub(" ", s)
    s = _NON_LETTER.sub(" ", s)
    return s.split()


def _undouble(w):
    return w[:-1] if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "aeioulsz" else w


def stem(w):
    """Small suffix-stripping stemmer (Porter-like, no external library)."""
    if len(w) <= 3:
        return w
    if w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("ied") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("ing") and len(w) > 5:
        w = _undouble(w[:-3])
    elif w.endswith("ed") and len(w) > 4:
        w = _undouble(w[:-2])
    elif w.endswith(("ches", "shes", "xes", "zes", "ses")) and len(w) > 4:
        w = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")) and len(w) > 3:
        w = w[:-1]
    if w.endswith("ly") and len(w) > 5:
        w = w[:-2]
    if w.endswith("e") and len(w) > 4:
        w = w[:-1]
    return w


def lemmatize(w, vocab):
    """Light dictionary-aware lemmatizer: strips an inflection only when the result is a word of the corpus."""
    for suf, rep in (("ies", "y"), ("ied", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if w.endswith(suf) and len(w) > len(suf) + 2:
            base = w[: -len(suf)] + rep
            for cand in (base, base + "e", _undouble(base)):
                if cand in vocab and cand != w:
                    return cand
    return w


def preprocess(s):
    """clean_text + stop-word removal + stemming. Returns a list of stemmed tokens."""
    return [stem(t) for t in clean_text(s) if t not in STOP_WORDS and len(t) > 1]


def light_text(s):
    """Lightly cleaned text for sentence embeddings (no stop-word removal, no stemming)."""
    return " ".join(clean_text(s))


# ---------------------------------------------------------------- tf-idf by hand
def tfidf_manual(corpus, doc_index, term):
    """TF = count(term in doc) / terms in doc;  IDF = ln(N / docs containing term);  returns TF * IDF.

    `corpus` is a list of token lists (or of strings, which are run through preprocess)."""
    docs = [preprocess(d) if isinstance(d, str) else list(d) for d in corpus]
    doc = docs[doc_index]
    if not doc:
        return 0.0
    tf = doc.count(term) / len(doc)
    df = sum(1 for d in docs if term in d)
    if df == 0:
        return 0.0
    return tf * math.log(len(docs) / df)


# ------------------------------------------------------------------- data/split
def split_tickets():
    tk = read_tickets()
    tr, te = train_test_split(tk, test_size=0.2, stratify=tk["category"], random_state=SEED)
    return tk, tr.reset_index(drop=True), te.reset_index(drop=True)


def per_class_table(y_true, y_pred, labels):
    rep = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    t = pd.DataFrame({l: rep[l] for l in labels}).T[["precision", "recall", "f1-score", "support"]]
    t["support"] = t["support"].astype(int)
    return t, rep["macro avg"]["f1-score"]


def cm_table(y_true, y_pred, labels):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(cm, index=[f"true {l}" for l in labels], columns=[f"pred {l}" for l in labels])


# ----------------------------------------------------------------------- MLP
def build_mlp(n_in, n_out, hidden=128, dropout=0.3):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_out))


def train_mlp(Xtr, ytr, Xte, yte, n_out, epochs=150, lr=1e-3, weight_decay=1e-4, batch_size=32):
    """Train the PyTorch classifier. Returns (model, loss_table, test_pred, test_proba, train_acc)."""
    import torch
    import torch.nn as nn
    torch.manual_seed(SEED)
    model = build_mlp(Xtr.shape[1], n_out)
    criterion = nn.CrossEntropyLoss()                      # takes raw logits + integer class indices
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    xt, yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.long)
    xe, ye = torch.tensor(Xte, dtype=torch.float32), torch.tensor(yte, dtype=torch.long)
    gen = torch.Generator().manual_seed(SEED)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(xt, yt), batch_size=batch_size,
                                         shuffle=True, generator=gen)
    rows = []
    for epoch in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for xb, yb in loader:
            optimizer.zero_grad()              # 1. clear gradients
            logits = model(xb)                 # 2. forward pass
            loss = criterion(logits, yb)       # 3. loss
            loss.backward()                    # 4. backward pass
            optimizer.step()                   # 5. parameter update
            total += loss.item() * len(xb)
            n += len(xb)
        if epoch % 10 == 0:
            model.eval()
            with torch.no_grad():              # monitoring only: no gradient, nothing is selected from it
                test_loss = criterion(model(xe), ye).item()
            rows.append({"epoch": epoch, "train loss": total / n, "test loss (monitor only)": test_loss})
    model.eval()
    with torch.no_grad():
        proba = torch.softmax(model(xe), dim=1).numpy()
        train_pred = model(xt).argmax(1).numpy()
    return model, pd.DataFrame(rows), proba.argmax(1), proba, float((train_pred == ytr).mean())


# ------------------------------------------------------------ error analysis
_OVERLAP = {
    frozenset({"refund_status", "payment_failure"}): "vocabulary overlap: both talk about money, accounts and amounts not received",
    frozenset({"wrong_or_missing_item", "food_quality"}): "vocabulary overlap: both mention the item/food that was delivered",
    frozenset({"late_delivery", "refund_status"}): "vocabulary overlap: waiting, days and status words appear in both",
    frozenset({"late_delivery", "wrong_or_missing_item"}): "vocabulary overlap around the order/delivery wording",
    frozenset({"app_or_account", "payment_failure"}): "vocabulary overlap: app, payment page and account words",
}


def likely_cause(text, true, pred):
    low = text.lower()
    if ", also " in low:
        frag = low.split(", also ", 1)[1].split(",")[0].strip()
        return f"second distracting complaint: the clause 'also {frag[:60]}' belongs to another category ({pred})"
    pair = _OVERLAP.get(frozenset({true, pred}))
    if pair:
        return pair
    if len(clean_text(text)) <= 6:
        return "ambiguity: very few content words after cleaning"
    return "ambiguity: wording is generic and shares words with the predicted class"


def main(skip_mlp=False):
    import platform
    import sklearn
    tk, tr, te = split_tickets()
    labels = sorted(tk.category.unique())
    L = ["# Text report (Part C)", "",
         f"Python {platform.python_version()}, scikit-learn {sklearn.__version__}, NumPy {np.__version__}, pandas {pd.__version__}.", ""]

    # 1. cleaning
    def pick(pred):
        m = tk[tk.ticket_text.map(pred)]
        return m.iloc[0] if len(m) else tk.iloc[0]
    picks = [pick(lambda s: "http" in s), pick(lambda s: "@support" in s), pick(lambda s: "#ORD" in s),
             pick(lambda s: s.isupper()), pick(lambda s: s.endswith("!!!"))]
    vocab_all = set(t for s in tk.ticket_text for t in clean_text(s))
    rows = [{"original": r.ticket_text, "clean_text": " ".join(clean_text(r.ticket_text)),
             "preprocess (stop words removed + stemmed)": " ".join(preprocess(r.ticket_text))} for r in picks]
    cnt = Counter(t for s in tk.ticket_text for t in clean_text(s) if t not in STOP_WORDS and len(t) > 1)
    diff = [(w, c) for w, c in cnt.most_common() if stem(w) != lemmatize(w, vocab_all)][:3]
    L += ["## 1. Text cleaning", "",
          "`clean_text` lowercases, removes web addresses, @mentions, `order #ORD...` references (before hashtags, so the "
          "reference disappears as a whole) and #hashtags, removes punctuation and digits, and tokenises (returns a list). "
          "`preprocess` also removes stop words (scikit-learn's English list, **except** not/no/nor/never/cannot, which "
          "carry meaning for care routing) and stems.", "", md_table(pd.DataFrame(rows), index=False), "",
          "Words from this corpus where stemming and lemmatization differ:", "",
          md_table(pd.DataFrame([{"word": w, "stemmed (chosen)": stem(w), "lemmatized (alternative)": lemmatize(w, vocab_all),
                                  "corpus count": c} for w, c in diff]), index=False), "",
          "**Chosen: stemming.** It needs no dictionary, is instant, and maps inflected forms of the same care "
          "concept (delay/delayed/delays, charge/charged) to one feature, which is what a routing classifier needs. Its "
          "non-word stems (e.g. 'arriv') are harmless because nobody reads them, whereas a lemmatizer would leave more "
          "inflected variants as separate features in a small corpus. The stemmer is written in `src/text.py` (no external "
          "library); the lemmatizer used for the comparison is a light, corpus-dictionary-aware one.", ""]
    # sanity: nothing forbidden survives
    bad = [s for s in tk.ticket_text if re.search(r"(http|www|@|#|[^a-z\s])", " ".join(clean_text(s)))]
    L += [f"Check on all {len(tk)} tickets: {len(bad)} cleaned outputs contain a URL, mention, hashtag, digit or punctuation.", ""]

    # 2. BoW and TF-IDF
    docs = [preprocess(s) for s in tk.ticket_text]
    bow = CountVectorizer(analyzer=preprocess).fit_transform(tk.ticket_text)
    tfv = TfidfVectorizer(analyzer=preprocess)
    tf = tfv.fit_transform(tk.ticket_text)
    zero = lambda m: 100 * (1 - m.nnz / (m.shape[0] * m.shape[1]))
    L += ["## 2. Bag of Words and TF-IDF", "",
          f"Vocabulary size (preprocessed tickets): **{len(tfv.vocabulary_)}**. Fitted on all 900 tickets here, for description only; "
          "classifier 1 re-fits its vectoriser on the training tickets alone.", "",
          md_table(pd.DataFrame({"matrix": ["Bag of Words (counts)", "TF-IDF (scikit-learn)"],
                                 "shape": [str(bow.shape), str(tf.shape)],
                                 "zero cells %": [zero(bow), zero(tf)]}), index=False, floatfmt="{:.2f}"), ""]
    di = next((i for i, d in enumerate(docs) if "refund" in d and len(d) >= 5), 0)
    term = "refund" if "refund" in docs[di] else docs[di][0]
    d = docs[di]
    n_docs, df_t = len(docs), sum(1 for x in docs if term in x)
    tf_val, idf_val = d.count(term) / len(d), math.log(n_docs / df_t)
    manual = tfidf_manual(docs, di, term)
    top5 = sorted(((tfidf_manual(docs, di, t), t) for t in set(d)), reverse=True)[:5]
    L += [f"### Manual TF-IDF for ticket {tk.ticket_id[di]}", "", f"Original: `{tk.ticket_text[di]}`", "",
          f"Preprocessed tokens: `{d}`", "", f"Term: `{term}`", "",
          f"1. count of `{term}` in the document = {d.count(term)}; total terms = {len(d)}  ->  TF = {d.count(term)}/{len(d)} = {tf_val:.6f}",
          f"2. total documents N = {n_docs}; documents containing `{term}` = {df_t}  ->  IDF = ln({n_docs}/{df_t}) = {idf_val:.6f}",
          f"3. TF x IDF = {tf_val:.6f} x {idf_val:.6f} = **{tf_val*idf_val:.6f}**",
          f"4. `tfidf_manual(docs, {di}, '{term}')` returns **{manual:.6f}**", "",
          "Five highest-scoring terms of this ticket under `tfidf_manual`:", "",
          md_table(pd.DataFrame([{"term": t, "tf-idf": s} for s, t in top5]), index=False, floatfmt="{:.6f}"), "",
          "(scikit-learn's TfidfVectorizer differs slightly: smoothed IDF `ln((1+N)/(1+df))+1` and L2 row normalisation.)", ""]

    # 3. balance
    L += ["## 3. Class balance", "", md_table(tk.category.value_counts().rename("tickets").to_frame().rename_axis("category")), ""]

    # 4. classifier 1
    pipe = Pipeline([("tfidf", TfidfVectorizer(analyzer=preprocess)),
                     ("clf", LogisticRegression(C=10, max_iter=2000, random_state=SEED))])
    pipe.fit(tr.ticket_text, tr.category)
    p1 = pipe.predict(te.ticket_text)
    t1, mf1 = per_class_table(te.category, p1, labels)
    os.makedirs("models", exist_ok=True)
    joblib.dump(pipe, TFIDF_MODEL)
    cm1 = cm_table(te.category, p1, labels)
    L += ["## 4. Classifier 1: TF-IDF + logistic regression", "",
          f"Split: 80/20 stratified on category, random_state=42 -> train {len(tr)}, test {len(te)} (30 per class). "
          "Vectoriser fitted on training tickets only; C = 10 fixed in advance.", "",
          md_table(t1.round(3), floatfmt="{:.3f}"), "", f"**Macro-F1 = {mf1:.4f}**", "", "Confusion matrix (rows = true, columns = predicted):", "",
          md_table(cm1), "", f"Row sums: {cm1.sum(axis=1).tolist()}. Saved to `{TFIDF_MODEL}`.", ""]
    res = {"tfidf_macro_f1": mf1}
    # 5. classifier 2
    p2 = mf2 = None
    if not skip_mlp:
        from src.embeddings import embed
        Xall = embed([light_text(s) for s in tk.ticket_text])
        assert Xall.shape[1] == 384
        idx_tr = tk.index[tk.ticket_id.isin(tr.ticket_id)]
        idx_te = tk.index[tk.ticket_id.isin(te.ticket_id)]
        emb = dict(zip(tk.ticket_id, Xall))
        Xtr = np.stack([emb[i] for i in tr.ticket_id]); Xte = np.stack([emb[i] for i in te.ticket_id])
        l2i = {l: i for i, l in enumerate(labels)}
        ytr = tr.category.map(l2i).to_numpy(); yte = te.category.map(l2i).to_numpy()
        import torch
        model, loss_tab, pred_i, proba2, train_acc = train_mlp(Xtr, ytr, Xte, yte, len(labels))
        torch.save(model.state_dict(), MLP_MODEL)
        p2 = np.array([labels[i] for i in pred_i])
        t2, mf2 = per_class_table(te.category, p2, labels)
        cm2 = cm_table(te.category, p2, labels)
        test_acc = float((p2 == te.category.to_numpy()).mean())
        first, last = loss_tab.iloc[0], loss_tab.iloc[-1]
        L += ["## 5. Classifier 2: sentence embeddings + PyTorch network", "",
              "Embeddings: `all-MiniLM-L6-v2` on lightly cleaned (not stemmed) tickets; matrix has 384 columns (asserted). "
              "Network: `Linear(384,128) - ReLU - Dropout(0.3) - Linear(128,6)`; `CrossEntropyLoss` on raw logits and integer labels; "
              "Adam, **learning rate 0.001**, **weight decay 1e-4 plus dropout 0.3** (small data, 720 training rows: dropout stops "
              "units co-adapting and weight decay keeps weights small, both reduce overfitting); 150 epochs, mini-batches of 32; "
              "five-step loop = zero_grad, forward, loss, backward, step. Evaluation uses `model.eval()` and `torch.no_grad()`.", "",
              md_table(loss_tab, index=False, floatfmt="{:.4f}"), "",
              f"Train accuracy (eval mode) {train_acc:.3f} vs test accuracy {test_acc:.3f}. Training loss fell from "
              f"{first['train loss']:.3f} (epoch 10) to {last['train loss']:.3f} (epoch 150) while the monitored test loss went from "
              f"{first['test loss (monitor only)']:.3f} to {last['test loss (monitor only)']:.3f}; "
              + ("the test loss stays close to the training loss and the accuracy gap is small, so there is little overfitting."
                 if train_acc - test_acc < 0.05 else
                 "the gap between train and test accuracy shows some overfitting, as expected for a network trained on only 720 rows.") + "", "",
              md_table(t2.round(3), floatfmt="{:.3f}"), "", f"**Macro-F1 = {mf2:.4f}**", "", md_table(cm2), "",
              f"Saved weights to `{MLP_MODEL}`.", ""]
        res["mlp_macro_f1"] = mf2
        json.dump(labels, open(LABELS_JSON, "w"))
    # 6. compare
    chosen = "tfidf" if (mf2 is None or mf1 >= mf2) else "mlp"
    L += ["## 6. Comparison and error analysis", ""]
    comp = pd.DataFrame({"TF-IDF + LR": t1["f1-score"]})
    if p2 is not None:
        comp["Embeddings + MLP"] = t2["f1-score"]
    comp.loc["MACRO-F1"] = [mf1] + ([mf2] if p2 is not None else [])
    L += [md_table(comp.round(4), floatfmt="{:.4f}"), ""]
    errs = []
    first_p, first_name = (p1, "TF-IDF + LR") if chosen == "tfidf" else (p2, "Embeddings + MLP")
    second = [(p2, "Embeddings + MLP")] if (chosen == "tfidf" and p2 is not None) else [(p1, "TF-IDF + LR")]
    for preds, name in [(first_p, first_name)] + second:
        for i in np.where(preds != te.category.to_numpy())[0]:
            if te.ticket_id[i] not in {e[0] for e in errs} and len(errs) < 8:
                errs.append((te.ticket_id[i], name, te.ticket_text[i], te.category[i], preds[i]))
    L += ["Misclassified test tickets (better classifier first, then the other one's errors; each ticket listed once):", "",
          md_table(pd.DataFrame([{"ticket": t, "made by": n, "text": x, "true": a, "predicted": b,
                                  "likely cause": likely_cause(x, a, b)} for t, n, x, a, b in errs]), index=False), "",
          f"{len(errs)} distinct errors listed; classifier 1 made {int((p1 != te.category.to_numpy()).sum())} test errors"
          + (f", classifier 2 made {int((p2 != te.category.to_numpy()).sum())}." if p2 is not None else "."), ""]
    why = {"tfidf": "it has the higher (or equal) test macro-F1, trains in a second, needs no model download at serving time, and is "
                    "easy to inspect (its weights are word weights)",
           "mlp": "it has the higher test macro-F1 and handles paraphrases that share no words"}[chosen]
    L += [f"**Classifier chosen for routing (Parts E and F): {'TF-IDF + logistic regression' if chosen == 'tfidf' else 'Embeddings + MLP'}** "
          f"because {why}. The comparison is made on the test set, the one permitted exception, so the macro-F1 gap is a "
          "slightly optimistic estimate.", "",
          "`classify_ticket(text)` returns `(category, confidence)` from the chosen classifier (confidence = highest class probability).", ""]
    json.dump({"classifier": chosen}, open(ROUTER_JSON, "w"))
    res["chosen"] = chosen
    json.dump(res, open(RESULTS_JSON, "w"), indent=2)
    open("docs/text_report.md", "w").write("\n".join(L) + "\n")
    print(res)


# --------------------------------------------------------------- inference
_ROUTER = {}


def classify_ticket(text):
    """Return (category, confidence) for a ticket using the classifier chosen in docs/text_report.md."""
    if not _ROUTER:
        which = "tfidf"
        if os.path.exists(ROUTER_JSON):
            which = json.load(open(ROUTER_JSON))["classifier"]
        _ROUTER["which"] = which
        if which == "tfidf":
            _ROUTER["model"] = joblib.load(TFIDF_MODEL)
        else:
            import torch
            labels = json.load(open(LABELS_JSON))
            m = build_mlp(384, len(labels))
            m.load_state_dict(torch.load(MLP_MODEL))
            m.eval()
            _ROUTER["model"], _ROUTER["labels"] = m, labels
    if _ROUTER["which"] == "tfidf":
        m = _ROUTER["model"]
        proba = m.predict_proba([text])[0]
        i = int(np.argmax(proba))
        return str(m.classes_[i]), float(proba[i])
    import torch
    from src.embeddings import embed
    with torch.no_grad():
        proba = torch.softmax(_ROUTER["model"](torch.tensor(embed([light_text(text)]))), dim=1)[0].numpy()
    i = int(np.argmax(proba))
    return _ROUTER["labels"][i], float(proba[i])


if __name__ == "__main__":
    import sys
    # re-import so that pickled objects refer to `src.text`, not `__main__`
    from src.text import main as _main
    _main(skip_mlp="--skip-mlp" in sys.argv)
