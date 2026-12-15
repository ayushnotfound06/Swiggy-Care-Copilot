"""Part A - exploratory analysis written to docs/eda_findings.md. Run: python -m src.eda"""
import numpy as np
import pandas as pd

from src.data import read_orders, iqr_fences, md_table

FOUR = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]


def main():
    raw = read_orders()
    df = raw.drop_duplicates().reset_index(drop=True)
    df["delay_min"] = df.actual_delivery_min - df.promised_eta_min
    L = ["# EDA findings (Part A)", "",
         f"Computed on the {len(df)} unique raw orders (80 duplicates dropped; missing values left as they are, "
         "pandas ignores them in these statistics).", "",
         "## (a) Five-number summaries", ""]
    rows, skews = [], {}
    for c in FOUR:
        s = df[c].dropna()
        rows.append({"column": c, "min": s.min(), "Q1": s.quantile(.25), "median": s.median(),
                     "Q3": s.quantile(.75), "max": s.max()})
        skews[c] = s.skew()
    L += [md_table(pd.DataFrame(rows), index=False, floatfmt="{:.2f}"), "", "Skewness (pandas `skew()`):", "",
          md_table(pd.DataFrame({"skewness": skews}).round(3)), ""]
    top = max(skews, key=lambda k: abs(skews[k]))
    reason = {
        "order_value_inr": "a few very large baskets (injected INR 4,500-9,000 orders plus the premium customer group) "
                           "stretch the right tail far beyond the median.",
        "actual_delivery_min": "most deliveries are near the promised time but a small share of orders suffer very long delays, "
                               "giving a long right tail.",
        "delivery_distance_km": "distances follow a gamma distribution with a long right tail of far-away orders.",
        "restaurant_rating": "ratings are capped at 5.0 so the tail can only extend to the left.",
    }[top]
    L += [f"**Most skewed: `{top}`** (skewness {skews[top]:.2f}); {reason}", "",
          "## (b) Outliers by the 1.5 x IQR rule", ""]
    orow = []
    for c in FOUR:
        s = df[c].dropna()
        q1, q3, lo, hi = iqr_fences(s)
        orow.append({"column": c, "lower fence": lo, "upper fence": hi,
                     "below lower": int((s < lo).sum()), "above upper": int((s > hi).sum()),
                     "total outliers": int(((s < lo) | (s > hi)).sum())})
    L += [md_table(pd.DataFrame(orow), index=False, floatfmt="{:.2f}"), "",
          "## (c) Correlation of each numeric column with `refund_requested` (sorted by |r|)", ""]
    num = df.select_dtypes("number").drop(columns=["refund_requested"])
    corr = num.corrwith(df.refund_requested)
    corr = corr.reindex(corr.abs().sort_values(ascending=False).index)
    L += [md_table(pd.DataFrame({"pearson r": corr}).round(4)), "",
          "`delay_min` (actual - promised) is derived and added only here for reference.", "",
          "## (d) Refund rate (% of orders with refund_requested = 1)", ""]
    for g in ["city_tier", "payment_mode", "weather"]:
        t = df.groupby(g).agg(orders=("refund_requested", "size"),
                              refund_rate_pct=("refund_requested", lambda x: x.mean() * 100)).round(2)
        L += [f"**By {g}**", "", md_table(t), ""]
    t = df.groupby("city_tier").refund_requested.mean() * 100
    L += [f"Overall refund rate: {df.refund_requested.mean()*100:.3f}%."]
    with open("docs/eda_findings.md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("wrote docs/eda_findings.md")


if __name__ == "__main__":
    main()
