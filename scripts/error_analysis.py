"""Where do the classifiers go wrong? -> results/error_analysis.md

  python scripts/error_analysis.py --data data/dataset \
      --main results/rerun_preds/preds_transformer_bert-base-turkish-cased_kap+news_seed42.parquet \
      --other results/preds_baseline_kap+news.parquet --out results

Error rates of the main model on the test split by family, KAP disclosure type, news source, LLM label
confidence, text length and company; overlap of errors with a second model; and a few misclassified
examples. The repository is public, so examples show only the first line of the text (the KAP form's
title line or the news headline), cut at 120 characters.
"""
import argparse
from pathlib import Path

import pandas as pd


def md(frame):
    """DataFrame -> Markdown table (index included), without the optional tabulate dependency."""
    frame = frame.reset_index()
    rows = [" | ".join(str(c) for c in frame.columns), " | ".join("---" for _ in frame.columns)]
    rows += [" | ".join(str(v) for v in r) for r in frame.itertuples(index=False)]
    return "\n".join(f"| {r} |" for r in rows)


def table(df, by, min_n=20, top=None):
    g = df.groupby(by).agg(n=("wrong", "size"), errors=("wrong", "sum"), error_rate=("wrong", "mean"),
                           negative_share=("label", lambda s: 1 - s.mean()))
    g = g[g["n"] >= min_n].sort_values("error_rate", ascending=False)
    if top:
        g = g.head(top)
    g["error_rate"] = (g["error_rate"] * 100).round(1)
    g["negative_share"] = (g["negative_share"] * 100).round(1)
    return md(g.rename(columns={"error_rate": "error %", "negative_share": "negative %"}))


def headline(text):
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    first = next((l for l in lines if l.startswith("Özet:")), lines[0] if lines else "")
    return first[:120].replace("|", "/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--main", required=True, help="predictions parquet of the main model")
    ap.add_argument("--other", help="predictions parquet of a second model (error overlap)")
    ap.add_argument("--examples", type=int, default=6)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    test = pd.read_parquet(Path(args.data) / "test.parquet")
    df = test.merge(pd.read_parquet(args.main)[["id", "pred", "p_pos"]], on="id")
    df["wrong"] = (df["pred"] != df["label"]).astype(int)
    df["kind"] = df.apply(lambda r: "ok" if not r.wrong else ("false negative" if r.label else "false positive"), axis=1)
    df["length"] = pd.cut(df["text"].str.len(), [0, 500, 1000, 2000, 4000, 10**6],
                          labels=["<500", "500-1k", "1k-2k", "2k-4k", ">4k"])
    df["type"] = df["title"].fillna("(news)")

    out = [f"# Error analysis\n\nMain model: `{Path(args.main).stem}`, test split (n={len(df)}), "
           f"error rate {df['wrong'].mean() * 100:.1f} %. `negative %` = share of negative labels in the group.\n"]
    out += ["## By family and error kind\n", md(df.groupby(["family", "kind"]).size().unstack(fill_value=0)), ""]
    out += ["## By LLM label confidence\n", table(df, ["family", "confidence"], min_n=1), ""]
    out += ["## By text length\n", table(df, ["family", "length"], min_n=1), ""]
    out += ["## KAP: by disclosure type (n ≥ 10)\n", table(df[df["family"] == "kap"], "type", min_n=10), ""]
    out += ["## News: by source (n ≥ 20)\n", table(df[df["family"] == "news"], "source"), ""]
    out += ["## Companies with the highest error rate (n ≥ 20)\n", table(df, "company", top=10), ""]
    out += ["## Calibration: error rate by model confidence\n",
            table(df.assign(conf=pd.cut((df["p_pos"] - 0.5).abs() * 2, [0, .5, .8, .95, 1.0001],
                                        labels=["<0.5", "0.5-0.8", "0.8-0.95", ">0.95"], include_lowest=True)),
                  "conf", min_n=1), ""]
    if args.other:
        o = pd.read_parquet(args.other)[["id", "pred"]].rename(columns={"pred": "pred_other"})
        m = df.merge(o, on="id")
        w2 = (m["pred_other"] != m["label"])
        both = (m["wrong"].astype(bool) & w2).sum()
        out += [f"## Error overlap with `{Path(args.other).stem}`\n",
                f"| | n |\n|---|---|\n| both wrong | {both} |\n| only main wrong | {(m['wrong'].astype(bool) & ~w2).sum()} |\n"
                f"| only other wrong | {(~m['wrong'].astype(bool) & w2).sum()} |\n| both right | {(~m['wrong'].astype(bool) & ~w2).sum()} |\n"]
    for fam in ("kap", "news"):
        for kind in ("false positive", "false negative"):
            ex = df[(df["family"] == fam) & (df["kind"] == kind)].sort_values("p_pos", ascending=(kind == "false negative"))
            if ex.empty:
                continue
            out += [f"## Examples: {fam}, {kind} (most confident first)\n",
                    "| company | LLM label | p(positive) | type / source | first line |", "|---|---|---|---|---|"]
            for r in ex.head(args.examples).itertuples():
                lab = "positive" if r.label else "negative"
                out.append(f"| {r.company} | {lab} ({r.confidence}) | {r.p_pos:.2f} | {r.type if fam == 'kap' else r.source} | {headline(r.text)} |")
            out.append("")
    path = Path(args.out) / "error_analysis.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
