"""Do positive/negative labels line up with what the share price did? (event study)

  python scripts/price_validation.py --prices C:/Users/Melih/Desktop/econ/data/raw --data data/dataset \
      --preds results/rerun_preds/preds_transformer_*.parquet results/preds_baseline_*.parquet --out results

For every (item, company) pair: event day 0 = the trading day whose close is the first one after publication
(Borsa Istanbul closes at 18:00 Istanbul time). Abnormal return AR = stock return - BIST 100 return (adjusted
close to adjusted close). Reported: AR on day -1 (before the item, a leakage check), CAR[0,1] and CAR[0,5],
mean per label with a Welch t-test between positive and negative, and the share of pairs whose CAR[0,1] sign
matches the label. Done for the LLM labels (all splits) and for each model's test predictions.
"""
import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

CLOSE_UTC_HOUR = 15   # 18:00 Istanbul (UTC+3)


def load_prices(folder):
    closes = {}
    for f in glob.glob(str(Path(folder) / "*.IS.parquet")):
        code = Path(f).name.split(".")[0]
        s = pd.read_parquet(f)["adj_close"]
        s.index = pd.to_datetime(s.index).normalize()
        closes[code] = s
    df = pd.DataFrame(closes).sort_index()
    return df.pct_change()          # daily returns; row t = close(t-1) -> close(t)


def event_index(days, published):
    """Position of the event day in the trading calendar for each publication time (UTC)."""
    t = pd.to_datetime(published, utc=True).dt.tz_convert(None)
    after_close = t.dt.hour >= CLOSE_UTC_HOUR
    day = t.dt.normalize() + pd.to_timedelta(after_close.astype(int), unit="D")
    return np.searchsorted(days.values, day.values)          # first trading day >= day


def car(ar, rows, cols, start, end):
    out = np.full(len(rows), np.nan)
    n = len(ar)
    for i, (r, c) in enumerate(zip(rows, cols)):
        if c is None or r + start < 1 or r + end >= n:
            continue
        out[i] = ar[r + start:r + end + 1, c].sum()
    return out


def welch(a, b):
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return None, None
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    t = (a.mean() - b.mean()) / se
    return t, math.erfc(abs(t) / math.sqrt(2))               # normal approximation (large samples)


def summarize(df, label_col):
    rows = {}
    for name, g in [("all", df)] + list(df.groupby("family")):
        res = {"n_with_prices": int(g["car01"].notna().sum())}
        for lab, nm in ((1, "positive"), (0, "negative")):
            h = g[g[label_col] == lab]
            res[nm] = {"n": int(h["car01"].notna().sum()),
                       **{k: round(float(h[k].mean() * 100), 3) for k in ("ar_m1", "car01", "car05")}}
        t, p = welch(g.loc[g[label_col] == 1, "car01"].values, g.loc[g[label_col] == 0, "car01"].values)
        res["diff_car01_pp"] = round(res["positive"]["car01"] - res["negative"]["car01"], 3)
        res["welch_t"], res["p_value"] = (round(t, 2), float(f"{p:.2g}")) if t is not None else (None, None)
        ok = g["car01"].notna()
        res["sign_agreement"] = round(float(((g.loc[ok, "car01"] > 0).astype(int) == g.loc[ok, label_col]).mean()), 3)
        rows[name] = res
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prices", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--preds", nargs="*", default=[])
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    ret = load_prices(args.prices)
    ar = ret.sub(ret["XU100"], axis=0).drop(columns="XU100")
    days, col = ar.index, {c: i for i, c in enumerate(ar.columns)}
    arr = ar.to_numpy()

    def with_returns(df):
        rows = event_index(days, df["published_at"])
        cols = [col.get(c) for c in df["company"]]
        return df.assign(ar_m1=car(arr, rows, cols, -1, -1), car01=car(arr, rows, cols, 0, 1),
                         car05=car(arr, rows, cols, 0, 5))

    data = pd.concat([pd.read_parquet(Path(args.data) / f"{s}.parquet").assign(split=s) for s in ("train", "val", "test")])
    data = with_returns(data)
    report = {"llm_labels_all_splits": summarize(data, "label"),
              "llm_labels_test": summarize(data[data["split"] == "test"], "label")}
    for pattern in args.preds:
        for f in sorted(glob.glob(pattern)):
            p = pd.read_parquet(f).merge(data[["id", "ar_m1", "car01", "car05"]], on="id", how="left")
            report[f"model:{Path(f).stem.removeprefix('preds_')}"] = summarize(p, "pred")

    out = Path(args.out)
    (out / "price_validation.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    lines = ["# Price validation (event study)", "",
             "Abnormal return = stock - BIST 100, in percentage points; day 0 = first close after publication.",
             "AR[-1] is the day before the item (should show no difference if there is no leakage).", "",
             "| Labels | Subset | n (pos / neg) | AR[-1] pos / neg | CAR[0,1] pos / neg | diff | Welch t (p) | sign agreement | CAR[0,5] pos / neg |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, parts in report.items():
        for sub, r in parts.items():
            lines.append(f"| {name} | {sub} | {r['positive']['n']} / {r['negative']['n']} | "
                         f"{r['positive']['ar_m1']} / {r['negative']['ar_m1']} | {r['positive']['car01']} / {r['negative']['car01']} | "
                         f"{r['diff_car01_pp']} | {r['welch_t']} ({r['p_value']}) | {r['sign_agreement']} | "
                         f"{r['positive']['car05']} / {r['negative']['car05']} |")
    (out / "price_validation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
