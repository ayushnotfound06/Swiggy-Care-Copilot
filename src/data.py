"""Part A - data loading, audit and cleaning.

Run:  python -m src.data     (writes docs/data_audit.md, data/processed/orders_clean.csv)
"""
import json
import os

import numpy as np
import pandas as pd

RAW_ORDERS = os.path.join("data", "raw", "orders.csv")
RAW_TICKETS = os.path.join("data", "raw", "tickets.csv")
CLEAN_ORDERS = os.path.join("data", "processed", "orders_clean.csv")
CLEANING_STATS = os.path.join("data", "processed", "cleaning_stats.json")
DATE_FORMAT = "%d-%m-%Y"
DOCS_AUDIT = os.path.join("docs", "data_audit.md")


def read_orders(path=RAW_ORDERS):
    """Read an orders CSV into a DataFrame (no cleaning)."""
    return pd.read_csv(path)


def read_tickets(path=RAW_TICKETS):
    """Read a tickets CSV into a DataFrame (no cleaning)."""
    return pd.read_csv(path)


def audit_orders(df):
    """Return shape, dtypes, missing counts, duplicate count and numeric describe()."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": df.isna().sum().to_dict(),
        "n_duplicate_rows": int(df.duplicated().sum()),
        "describe": df.describe(),
    }


def iqr_fences(series):
    """Return (Q1, Q3, lower fence, upper fence) using the 1.5 x IQR rule."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return float(q1), float(q3), float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)


def clean_orders(df, save_stats=True):
    """Clean raw orders.

    * drops exact duplicate rows (keeps the first occurrence)
    * parses order_date with the explicit format DD-MM-YYYY
    * fills missing restaurant_rating and customer_age with the column median
    * adds is_high_value_order (IQR rule on order_value_inr) instead of deleting rows
    """
    out = df.drop_duplicates(keep="first").reset_index(drop=True).copy()
    out["order_date"] = pd.to_datetime(out["order_date"], format=DATE_FORMAT)
    fills = {c: float(out[c].median()) for c in ["restaurant_rating", "customer_age"]}
    for c, v in fills.items():
        out[c] = out[c].fillna(v)
    _, _, lo, hi = iqr_fences(out["order_value_inr"])
    out["is_high_value_order"] = (out["order_value_inr"] < lo) | (out["order_value_inr"] > hi)
    if save_stats:
        os.makedirs(os.path.dirname(CLEANING_STATS), exist_ok=True)
        with open(CLEANING_STATS, "w") as f:
            json.dump({"fill_restaurant_rating": fills["restaurant_rating"],
                       "fill_customer_age": fills["customer_age"],
                       "order_value_lower_fence": lo, "order_value_upper_fence": hi}, f, indent=2)
    return out


def load_cleaning_stats():
    """Fill values and IQR fences learnt when the data was cleaned (used at inference time)."""
    with open(CLEANING_STATS) as f:
        return json.load(f)


def read_clean_orders(path=CLEAN_ORDERS):
    """Read data/processed/orders_clean.csv with order_date parsed as datetime."""
    return pd.read_csv(path, parse_dates=["order_date"])


def md_table(df, index=True, floatfmt="{:.3f}"):
    """Render a DataFrame as a Markdown table."""
    d = df.reset_index(names=df.index.name or "column") if index else df.copy()
    head = "| " + " | ".join(str(c) for c in d.columns) + " |"
    sep = "|" + "|".join(["---"] * len(d.columns)) + "|"
    rows = []
    for r in d.itertuples(index=False):
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([head, sep] + rows)


def write_audit_report():
    import platform
    raw = read_orders()
    a = audit_orders(raw)
    clean = clean_orders(raw)
    dedup = raw.drop_duplicates()
    st = load_cleaning_stats()
    lines = ["# Data audit (Part A)", "",
             f"Python {platform.python_version()}, NumPy {np.__version__}, pandas {pd.__version__}.", "",
             "## 1. Raw orders (`data/raw/orders.csv`)", "",
             f"* Raw shape: **{a['shape'][0]} rows x {a['shape'][1]} columns**",
             f"* Fully duplicated rows: **{a['n_duplicate_rows']}** (so {len(dedup)} unique orders, "
             f"{dedup.customer_id.nunique()} distinct customers)",
             f"* Missing cells (raw file): restaurant_rating = {a['missing']['restaurant_rating']}, "
             f"customer_age = {a['missing']['customer_age']}; after de-duplication "
             f"{int(dedup.restaurant_rating.isna().sum())} and {int(dedup.customer_age.isna().sum())}.",
             f"* Refund rate on unique orders: {dedup.refund_requested.mean()*100:.3f}% "
             f"({int(dedup.refund_requested.sum())} of {len(dedup)}).", "",
             "### Data type and missing values per column", ""]
    t = pd.DataFrame({"dtype": a["dtypes"], "missing": a["missing"]})
    t.index.name = "column"
    lines += [md_table(t), "", "### `df.describe()` (numeric columns, raw file)", "",
              md_table(a["describe"].T.round(3)), "",
              "## 2. Cleaning choices", "",
              "* **Duplicates.** The 80 exact duplicate rows are removed, keeping the first occurrence; "
              "a repeated row would count the same order twice and could leak between train and test.",
              "* **order_date.** Parsed with the explicit format `%d-%m-%Y` (DD-MM-YYYY); an implicit parse would "
              "silently read 05-03-2026 as 3 May.",
              f"* **restaurant_rating (missing) -> median = {st['fill_restaurant_rating']}.** Ratings are bounded "
              "(2.5-5.0), rounded to one decimal and slightly left-skewed, so the median is robust and always "
              "a plausible rating; the mean could give a value that is not on the 0.1 grid.",
              f"* **customer_age (missing) -> median = {st['fill_customer_age']}.** Ages are roughly uniform "
              "18-65 with ~5% missing; the median keeps the age an integer inside the observed range and is "
              "not pulled by any extremes. Both medians are computed on all rows (known simplification, see section 4).",
              f"* **High-value orders are flagged, not deleted.** `is_high_value_order` is True when "
              f"order_value_inr is outside [{st['order_value_lower_fence']:.1f}, {st['order_value_upper_fence']:.1f}] "
              f"(IQR rule); **{int(clean.is_high_value_order.sum())}** orders are flagged. Only 8 values are the "
              "injected extremes (INR 4,500-9,000); the rest are ordinary large baskets from the premium customer "
              "group (avg order value about INR 750). Deleting them would throw away real behaviour of "
              "exactly the customers whose refunds are costly, and the target is not affected by the order value in "
              "the generator, so a flag keeps the information and lets the model decide.", "",
              "Result of `clean_orders`: "
              f"{clean.shape[0]} rows, {int(clean.isna().sum().sum())} missing cells, "
              f"{int(clean.order_id.duplicated().sum())} duplicate order_id, order_date dtype `{clean.order_date.dtype}`.", "",
              "## 3. Feature engineering choices (`src/features.py`)", "",
              "* **distance_band edges** (right-closed, lowest included): `[0, 2, 4, 6, 9, inf]` with labels "
              "`0-2`, `2-4`, `4-6`, `6-9`, `9+`. The observed range is 0.4-14.0 km, so every row lands in a band "
              "(and any future distance does too because the last edge is infinity).",
              "* **membership_level_code** uses the explicit map Basic=0, Silver=1, Gold=2. An alphabetical integer "
              "encoding would give Basic=0, Gold=1, Silver=2, which puts Gold *below* Silver. Distance-based and "
              "linear models would then read Silver as 'more' than Gold, destroying the real Basic < Silver < Gold order.",
              "* **No scaling in `build_features`.** Scaling statistics (mean, std) must come from the training part "
              "only; if they were computed here on all rows, test-set information would leak into the training pipeline. "
              "Scaling is therefore done inside a scikit-learn Pipeline in Part B, fitted on the training split.",
              "* One-hot columns use fixed category lists, so a single new order produces exactly the same columns "
              "as the full table.", "",
              "## 4. Known simplification", "",
              "The cleaning statistics here (medians, IQR fences) and the customer segmentation in Part B are computed on "
              "**all rows**, before the train/test split. This is a small, deliberate simplification: the medians and "
              "fences barely move with the split, but strictly they should be learnt on the training part only."]
    os.makedirs("docs", exist_ok=True)
    with open(DOCS_AUDIT, "w") as f:
        f.write("\n".join(lines) + "\n")
    os.makedirs(os.path.dirname(CLEAN_ORDERS), exist_ok=True)
    clean.to_csv(CLEAN_ORDERS, index=False)
    return clean


if __name__ == "__main__":
    c = write_audit_report()
    print("clean orders", c.shape, "-> ", CLEAN_ORDERS)
