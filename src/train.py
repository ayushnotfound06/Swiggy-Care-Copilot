"""Part B tasks 2-9 - split, baselines, ensembles, tuning, threshold, interpretation, fairness, versioning.

Run:  python -m src.train        (needs data/processed/orders_model.csv from src.segments)
Writes docs/modelling_report.md, models/model_v1.pkl, models/model_v2.pkl, models/model_registry.md
and rewrites RISK_THRESHOLD in src/predict.py.
"""
import datetime
import json
import os
import re

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import md_table
from src.features import to_model_matrix
from src.segments import ORDERS_MODEL_CSV

SEED = 42
COST_FP, COST_FN = 15, 120
THRESHOLDS = [0.2, 0.3, 0.4, 0.5]
TUNING_SCORER = "average_precision"
RESULTS_JSON = os.path.join("data", "processed", "results_model.json")
SKF = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


# ----------------------------------------------------------------------------- helpers
def make_logreg(kind="l2", C=0.1):
    """Logistic regression with L2 (default) or L1 penalty, written for old and new scikit-learn APIs."""
    new_api = tuple(int(x) for x in sklearn.__version__.split(".")[:2]) >= (1, 8)
    if kind == "l1":
        if new_api:
            return LogisticRegression(l1_ratio=1.0, solver="saga", C=C, max_iter=5000, random_state=SEED)
        return LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=5000, random_state=SEED)
    if new_api:
        return LogisticRegression(l1_ratio=0.0, C=C, max_iter=5000, random_state=SEED)
    return LogisticRegression(penalty="l2", C=C, max_iter=5000, random_state=SEED)


def solver_of(est):
    return est.solver


def make_lr():
    return Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=5000, random_state=SEED))])


def make_rf():
    return RandomForestClassifier(n_estimators=300, oob_score=True, random_state=SEED, n_jobs=-1)


def make_xgb(**kw):
    from xgboost import XGBClassifier
    params = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                  eval_metric="logloss", random_state=SEED, n_jobs=1)
    params.update(kw)
    return XGBClassifier(**params)


def metrics_at(y, proba, thr=0.5):
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0), "roc_auc": roc_auc_score(y, proba)}


def cm_md(m):
    return md_table(pd.DataFrame({"pred 0 (no refund)": [m["tn"], m["fn"]], "pred 1 (refund)": [m["fp"], m["tp"]]},
                                 index=pd.Index(["true 0 (no refund)", "true 1 (refund)"], name="")), floatfmt="{:.3f}")


def overfit_text(train_auc, cv_mean):
    gap = train_auc - cv_mean
    if gap > 0.15:
        verdict = "clear overfitting"
    elif gap > 0.05:
        verdict = "some overfitting"
    else:
        verdict = "no meaningful overfitting"
    return f"train ROC AUC {train_auc:.3f} vs CV {cv_mean:.3f}: gap {gap:.3f} -> {verdict}"


def load_xy():
    df = pd.read_csv(ORDERS_MODEL_CSV)
    n_seg = int(df.segment.nunique())
    X = to_model_matrix(df, n_seg)
    return df, X, df["refund_requested"].astype(int), n_seg


# ----------------------------------------------------------------------------- main
def main():
    df, X, y, n_seg = load_xy()
    L = ["# Modelling report (Part B)", "",
         f"scikit-learn {sklearn.__version__}, pandas {pd.__version__}, NumPy {np.__version__}. "
         "All splits and models use random_state=42.", ""]
    seg_part = os.path.join("data", "processed", "_report_segments.md")
    if os.path.exists(seg_part):
        L += [open(seg_part).read(), ""]

    # ---- 2. split
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    split = pd.DataFrame({"part": ["train", "test"], "rows": [len(ytr), len(yte)],
                          "no refund (0)": [int((ytr == 0).sum()), int((yte == 0).sum())],
                          "refund (1)": [int(ytr.sum()), int(yte.sum())],
                          "refund rate %": [ytr.mean() * 100, yte.mean() * 100]})
    L += ["## 2. Train/test split", "",
          f"80/20 split, stratified on refund_requested (overall refund rate {y.mean()*100:.3f}%). "
          f"Segment is one-hot encoded ({n_seg} columns); the model has {X.shape[1]} features.", "",
          md_table(split, index=False), ""]

    # ---- 3. baselines
    always_acc = float((yte == 0).mean())
    L += ["## 3. Baselines and the right metric", "",
          f"A model that always predicts 'no refund' has test accuracy **{always_acc:.4f}**. "
          "Accuracy is a poor measure here because about nine in ten orders are not refunded, so a model that never "
          "flags anything scores ~89% while catching zero refunds. Precision, recall, F1 and ROC AUC look at the rare "
          "refund class directly.", ""]
    base = {"Logistic regression": make_lr(), "Random forest": make_rf(), "XGBoost": make_xgb()}
    rows, cvrows, fitted, bproba = [], [], {}, {}
    for name, est in base.items():
        est.fit(Xtr, ytr)
        fitted[name] = est
        p = est.predict_proba(Xte)[:, 1]
        bproba[name] = p
        m = metrics_at(yte, p, 0.5)
        cv = cross_val_score(make_lr() if name == "Logistic regression" else
                             (make_rf() if name == "Random forest" else make_xgb()),
                             Xtr, ytr, cv=SKF, scoring="roc_auc", n_jobs=1)
        tr_auc = roc_auc_score(ytr, est.predict_proba(Xtr)[:, 1])
        rows.append({"model": name, **{k: m[k] for k in ["precision", "recall", "f1", "roc_auc"]},
                     "cv_auc_mean": cv.mean(), "cv_auc_std": cv.std(), "train_auc": tr_auc})
        cvrows.append((name, tr_auc, cv.mean(), m))
    lr_m = metrics_at(yte, bproba["Logistic regression"], 0.5)
    L += ["Logistic regression on standardised features (scaler fitted on the training part only, inside a Pipeline). "
          "Test-set confusion matrix at threshold 0.5:", "", cm_md(lr_m), "",
          f"Precision {lr_m['precision']:.3f}, recall {lr_m['recall']:.3f}, F1 {lr_m['f1']:.3f}, "
          f"ROC AUC {lr_m['roc_auc']:.3f}.", ""]
    rf_m = metrics_at(yte, bproba["Random forest"], 0.5)
    xg_m = metrics_at(yte, bproba["XGBoost"], 0.5)
    L += ["## 4. Ensembles and 5-fold stratified cross-validation", "",
          "Test metrics at threshold 0.5; CV = mean and standard deviation of ROC AUC over 5 stratified folds of the "
          "training part.", "", md_table(pd.DataFrame(rows), index=False), "",
          "Test confusion matrices at 0.5:", "", "*Random forest*", "", cm_md(rf_m), "", "*XGBoost*", "", cm_md(xg_m), "",
          "**Overfitting check (training AUC minus cross-validated AUC):**", ""]
    for name, tr, cvm, _ in cvrows:
        L.append(f"* {name}: {overfit_text(tr, cvm)}.")
    L.append("")
    L.append(f"Random forest out-of-bag score (accuracy): {fitted['Random forest'].oob_score_:.4f}.")
    L.append("")

    # ---- v1: best untuned baseline by cross-validated AUC (not by test)
    best_base = max(rows, key=lambda r: r["cv_auc_mean"])["model"]
    joblib.dump(fitted[best_base], "models/model_v1.pkl")
    with open("models/feature_columns.json", "w") as f:
        json.dump(list(X.columns), f, indent=1)

    # ---- 5. tuning
    rf_grid = {"n_estimators": [200, 400], "max_depth": [4, 6, 10], "min_samples_leaf": [5, 10, 20]}
    gs = GridSearchCV(RandomForestClassifier(random_state=SEED, n_jobs=1), rf_grid, cv=SKF,
                      scoring=TUNING_SCORER, n_jobs=-1, refit=True)
    gs.fit(Xtr, ytr)
    xgb_dist = {"n_estimators": [100, 200, 300, 400], "max_depth": [2, 3, 4, 5],
                "learning_rate": [0.01, 0.03, 0.05, 0.1], "subsample": [0.6, 0.8, 1.0],
                "colsample_bytree": [0.6, 0.8, 1.0], "min_child_weight": [1, 3, 5]}
    N_ITER = 20
    rs = RandomizedSearchCV(make_xgb(), xgb_dist, n_iter=N_ITER, cv=SKF, scoring=TUNING_SCORER,
                            random_state=SEED, n_jobs=-1, refit=True)
    rs.fit(Xtr, ytr)
    space = int(np.prod([len(v) for v in xgb_dist.values()]))
    tuned = {"Random forest (grid)": gs, "XGBoost (randomized)": rs}
    trow, tproba = [], {}
    for name, s in tuned.items():
        p = s.best_estimator_.predict_proba(Xte)[:, 1]
        tproba[name] = p
        m = metrics_at(yte, p, 0.5)
        trow.append({"model": name, f"cv {TUNING_SCORER}": s.best_score_, "candidates evaluated": len(s.cv_results_["params"]),
                     "precision": m["precision"], "recall": m["recall"], "f1": m["f1"], "roc_auc": m["roc_auc"]})
    champ_name = max(tuned, key=lambda n: tuned[n].best_score_)
    champ = tuned[champ_name].best_estimator_
    L += ["## 5. Hyperparameter tuning", "",
          f"Scoring metric: **{TUNING_SCORER}** (area under the precision-recall curve). With only ~11% positives, "
          "ROC AUC is dominated by the many easy negatives, while average precision only rewards ranking the rare "
          "refunds near the top, which is what proactive checks need. Both searches use the same 5-fold stratified CV on the "
          "training part.", "",
          f"* **GridSearchCV (random forest)**: grid {rf_grid} = {len(gs.cv_results_['params'])} combinations "
          f"x 5 folds = {len(gs.cv_results_['params'])*5} fits.",
          f"* **RandomizedSearchCV (XGBoost)**: n_iter = {N_ITER} candidates drawn from a space of {space} combinations "
          f"x 5 folds = {N_ITER*5} fits (a full grid would need {space*5}).", "",
          f"RF best_params_: `{gs.best_params_}`  (CV {TUNING_SCORER} = {gs.best_score_:.4f})", "",
          f"XGBoost best_params_: `{rs.best_params_}`  (CV {TUNING_SCORER} = {rs.best_score_:.4f})", "",
          "Test-set metrics of each tuned `best_estimator_` (threshold 0.5):", "", md_table(pd.DataFrame(trow), index=False), "",
          f"**Champion: {champ_name}**, chosen by the higher cross-validated {TUNING_SCORER} (not by test score).", ""]
    joblib.dump(champ, "models/model_v2.pkl")

    # ---- 6. threshold with cost
    p = tproba[champ_name]
    trs = []
    for t in THRESHOLDS:
        m = metrics_at(yte, p, t)
        trs.append({"threshold": t, "TP": m["tp"], "FP": m["fp"], "FN": m["fn"], "TN": m["tn"],
                    "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
                    "total cost INR": COST_FP * m["fp"] + COST_FN * m["fn"]})
    tt = pd.DataFrame(trs)
    best_t = float(tt.loc[tt["total cost INR"].idxmin(), "threshold"])
    L += ["## 6. Decision threshold with a cost", "",
          f"Cost model: each false positive INR {COST_FP}, each false negative INR {COST_FN}. "
          "**This table is computed on the test set and the cheapest threshold is chosen from it; the cost estimate "
          "is therefore slightly optimistic (a decision made on the test set, a stated limitation).** "
          f"For calibrated probabilities the textbook optimum would be {COST_FP}/({COST_FP}+{COST_FN}) = "
          f"{COST_FP/(COST_FP+COST_FN):.3f}, below the lowest grid value 0.2.", "",
          md_table(tt, index=False), "", f"**Cheapest threshold: {best_t}**, recorded as `RISK_THRESHOLD` in `src/predict.py`.", ""]
    src = open("src/predict.py").read()
    src = re.sub(r"^RISK_THRESHOLD = .*$", f"RISK_THRESHOLD = {best_t}", src, flags=re.M)
    open("src/predict.py", "w").write(src)

    # ---- 7. regularisation and interpretation
    sc = StandardScaler().fit(Xtr)
    Ztr = pd.DataFrame(sc.transform(Xtr), columns=X.columns, index=Xtr.index)
    l2 = make_logreg("l2").fit(Ztr, ytr)
    l1 = make_logreg("l1").fit(Ztr, ytr)
    c1, c2 = l1.coef_[0], l2.coef_[0]
    removed = [c for c, v in zip(X.columns, c1) if v == 0]
    L += ["## 7. Regularisation and interpretation", "",
          f"Same standardised training data, C = 0.1 for both. L2 solver: `{solver_of(l2)}`; "
          f"L1 solver: `{solver_of(l1)}` (the default lbfgs cannot do L1).", "",
          md_table(pd.DataFrame({"penalty": ["L2", "L1"], "zero coefficients": [int((c2 == 0).sum()), int((c1 == 0).sum())],
                                 "non-zero": [int((c2 != 0).sum()), int((c1 != 0).sum())]}), index=False), "",
          f"Features removed by L1 ({len(removed)}): {', '.join(removed) if removed else 'none'}.", ""]
    rf = fitted["Random forest"]
    imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    top10 = imp.head(10).index.tolist()
    pi = permutation_importance(rf, Xte, yte, scoring="roc_auc", n_repeats=10, random_state=SEED, n_jobs=1)
    pim = pd.Series(pi.importances_mean, index=X.columns)
    pis = pd.Series(pi.importances_std, index=X.columns)
    ti = pd.DataFrame({"feature": top10, "impurity importance": imp[top10].values,
                       "permutation importance (AUC drop, test)": pim[top10].values,
                       "perm. std": pis[top10].values})
    noise = [f for f in top10 if pim[f] <= pis[f]]
    delay_family = {"delay_min", "delay_ratio", "actual_delivery_min"}
    sensible = [f for f in top10 if f in delay_family | {"restaurant_rating", "items_count", "payment_mode_Wallet"}]
    other = [f for f in top10 if f not in sensible]
    bs_text = (f"**Business sense.** {', '.join(sensible) if sensible else 'No top-ten feature'} fit the business story: "
               "lateness against the promise and poorly rated restaurants are what makes customers ask for refunds. "
               f"{', '.join(other) if other else 'No other feature'} {'have' if other else 'is in the top ten'} no causal story "
               "- impurity importance favours continuous columns with many split points, so a pure-noise column can rank "
               "high; the permutation column shows which of them really matter.")
    L += [f"Random forest (untuned baseline) out-of-bag score: **{rf.oob_score_:.4f}**. Ten most important features:", "",
          md_table(ti.round(4), index=False, floatfmt="{:.4f}"), "",
          "Permutation importance is computed on the test set with `scoring='roc_auc'` (reporting only; nothing is chosen from it).", "",
          bs_text, "",
          f"**No real signal (mean permutation importance not above its own standard deviation over 10 repeats):** "
          f"{', '.join(noise) if noise else 'none of the ten'}.", ""]

    # ---- 8. fairness
    thr = best_t
    pred = (p >= thr).astype(int)
    tier = df.loc[Xte.index, "city_tier"]
    frows = []
    for g in ["Metro", "Tier-2"]:
        mk = (tier == g).to_numpy()
        yy, pp = yte.to_numpy()[mk], pred[mk]
        frows.append({"group": g, "n": int(mk.sum()), "positives": int(yy.sum()),
                      "actual refund rate": yy.mean(), "share predicted risky": pp.mean(),
                      "recall": recall_score(yy, pp, zero_division=0),
                      "precision": precision_score(yy, pp, zero_division=0)})
    ft = pd.DataFrame(frows)
    gap = {c: abs(ft.iloc[0][c] - ft.iloc[1][c]) for c in ["share predicted risky", "recall", "precision"]}
    r0, r1 = ft.iloc[0]["actual refund rate"], ft.iloc[1]["actual refund rate"]
    base_text = ("Tier-2 orders are refunded more often in the test set (" + f"{r1:.3f} vs {r0:.3f}" + "), so part of the gap reflects a real "
                 "base-rate difference (Tier-2 deliveries are later) rather than model bias." if r1 > r0 + 0.005 else
                 "The actual refund rates are similar (" + f"{r1:.3f} vs {r0:.3f}" + "), so the gap is not explained by a base-rate "
                 "difference in this test set and is driven by the model's higher scores for Tier-2 orders (they are delayed more).")
    def verdict(c, tol):
        return "acceptable" if gap[c] <= tol else "not clearly acceptable"
    L += ["## 8. Fairness check (city_tier, champion at RISK_THRESHOLD, test set)", "",
          md_table(ft, index=False), "",
          md_table(pd.DataFrame({"metric": list(gap), "absolute gap": list(gap.values())}), index=False), "",
          f"* Demographic parity (share flagged): gap {gap['share predicted risky']:.3f} -> "
          f"{verdict('share predicted risky', 0.10)} (tolerance 0.10). " + base_text,
          f"* Equalized odds, recall: gap {gap['recall']:.3f} -> {verdict('recall', 0.10)}; precision: gap "
          f"{gap['precision']:.3f} -> {verdict('precision', 0.10)} (tolerance 0.10).",
          "* Mitigation to try if a gap is not acceptable: fit a separate threshold per city_tier (post-processing) so that "
          "recall is equalised, or re-weight Tier-2 training rows; then re-check cost.",
          f"* **Indicative only:** Tier-2 has {int(ft.iloc[1]['positives'])} positive test orders, so these gaps carry wide "
          "uncertainty.", ""]

    # ---- 9. versioning
    today = datetime.date.today().isoformat()
    v1_m = metrics_at(yte, bproba[best_base], 0.5)
    v2_m = metrics_at(yte, p, 0.5)
    v2_t = metrics_at(yte, p, best_t)
    reg = ["# Model registry", "",
           "| version | file | training data | model type | key hyperparameters | test ROC AUC | test F1 (threshold 0.5) | date |",
           "|---|---|---|---|---|---|---|---|",
           f"| v1 | models/model_v1.pkl | data/processed/orders_model.csv (train 80%, {len(ytr)} rows) | "
           f"{best_base} (untuned baseline, best baseline by CV ROC AUC) | "
           f"{json.dumps({k: v for k, v in fitted[best_base].get_params().items() if k in ('n_estimators','max_depth','learning_rate','C','max_iter')} if best_base != 'Logistic regression' else {'C': 1.0, 'scaler': 'StandardScaler'}, default=str)} "
           f"| {v1_m['roc_auc']:.4f} | {v1_m['f1']:.4f} | {today} |",
           f"| v2 | models/model_v2.pkl | data/processed/orders_model.csv (train 80%, {len(ytr)} rows) | "
           f"{champ_name} tuned champion (selected by CV {TUNING_SCORER}) | "
           f"{json.dumps(tuned[champ_name].best_params_, default=str)} | {v2_m['roc_auc']:.4f} | {v2_m['f1']:.4f} | {today} |", "",
           f"v2 is served with RISK_THRESHOLD = {best_t}: F1 at that threshold = {v2_t['f1']:.4f}, recall {v2_t['recall']:.4f}, "
           f"precision {v2_t['precision']:.4f}."]
    open("models/model_registry.md", "w").write("\n".join(reg) + "\n")
    L += ["## 9. Versioning", "", "See `models/model_registry.md`:", "", "\n".join(reg[2:6]), "",
          "`src/predict.py` exposes `load_model('v1' | 'v2')`, `predict_one` and `predict_batch`.", ""]
    open("docs/modelling_report.md", "w").write("\n".join(L) + "\n")
    res = {"champion": champ_name, "risk_threshold": best_t, "v2_roc_auc": v2_m["roc_auc"], "v2_f1_at_0.5": v2_m["f1"],
           "v2_precision_at_thr": v2_t["precision"], "v2_recall_at_thr": v2_t["recall"], "v2_f1_at_thr": v2_t["f1"],
           "v1_model": best_base, "v1_roc_auc": v1_m["roc_auc"], "v1_f1": v1_m["f1"],
           "cv_best_score": float(tuned[champ_name].best_score_), "tuning_scorer": TUNING_SCORER,
           "fairness": ft.to_dict("records")}
    json.dump(res, open(RESULTS_JSON, "w"), indent=2, default=float)
    print("champion", champ_name, "threshold", best_t)


if __name__ == "__main__":
    main()
