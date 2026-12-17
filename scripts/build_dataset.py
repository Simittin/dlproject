"""LLM labels + item texts -> binary train/val/test sets with a chronological split.

  python scripts/build_dataset.py \
      --set kap  labeling/input/kap_selected.jsonl  labeling/output_qwen2.5-14b-instruct-awq/KAP \
      --set news labeling/input/news_selected.jsonl labeling/output_qwen2.5-14b-instruct-awq/NEWS \
      --out data/dataset

Proposal steps implemented here:
  - drop neutral, low-confidence and invalid labels -> binary positive (1) / negative (0)
  - remove templated repeats: daily share-buyback notices are kept once per company per month
  - chronological split (defaults: train < 2025-07-01 <= val < 2026-01-01 <= test < 2026-07-01), dropping
    items published within --gap-days before a boundary so copies of one story do not straddle it
Writes train/val/test.parquet (columns: id, family, company, company_name, published_at, source, title,
confidence, label, text) and stats.json. Class balancing is left to training (class weights).
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labeling" / "tools"))
from common import STOCKS  # noqa: E402

BUYBACK = "Payların Geri Alınmasına İlişkin Bildirim"


def load_labels(folder):
    rows = []
    for f in sorted(Path(folder).glob("*.jsonl")):
        rows += [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines()]
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", nargs=3, action="append", required=True, metavar=("FAMILY", "SELECTED_JSONL", "LABEL_DIR"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-start", default="2025-07-01")
    ap.add_argument("--test-start", default="2026-01-01")
    ap.add_argument("--end", default="2026-07-01")
    ap.add_argument("--gap-days", type=int, default=3)
    args = ap.parse_args()

    stats, parts = {}, []
    for family, selected, label_dir in args.set:
        items = pd.read_json(selected, lines=True, dtype={"record_id": str})
        labels = load_labels(label_dir)
        df = items.merge(labels[["record_id", "company", "label", "confidence"] +
                                (["invalid"] if "invalid" in labels else [])],
                         on=["record_id", "company"], how="inner")
        s = Counter({"labeled_pairs": len(df)})
        s.update({f"label={k}": int(v) for k, v in df["label"].value_counts().items()})
        if "invalid" in df:
            s["invalid"] = int(df["invalid"].fillna(False).sum())
            df = df[~df["invalid"].fillna(False).astype(bool)]
        df = df[(df["label"] != "neutral") & (df["confidence"] != "low")]
        s["binary_kept"] = len(df)
        if "title" in df:
            df["month"] = df["published_at"].astype(str).str[:7]
            is_bb = df["title"].eq(BUYBACK)
            dup = is_bb & df.sort_values("published_at").duplicated(["company", "month"]).reindex(df.index)
            s["buyback_repeats_removed"] = int(dup.sum())
            df = df[~dup].drop(columns="month")
        else:
            df["title"] = None
        if "source" not in df:
            df["source"] = family.upper()
        df["family"] = family
        stats[family] = dict(s)
        parts.append(df)

    df = pd.concat(parts, ignore_index=True)
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True, format="ISO8601")
    df["label"] = (df["label"] == "positive").astype(int)
    df["company_name"] = df["company"].map(STOCKS)
    df["id"] = df["record_id"] + "|" + df["company"]
    t = df["published_at"]
    bounds = {"val": pd.Timestamp(args.val_start, tz="UTC"), "test": pd.Timestamp(args.test_start, tz="UTC")}
    end = pd.Timestamp(args.end, tz="UTC")
    gap = pd.Timedelta(days=args.gap_days)
    in_gap = ((t >= bounds["val"] - gap) & (t < bounds["val"])) | ((t >= bounds["test"] - gap) & (t < bounds["test"]))
    split = pd.Series("train", index=df.index)
    split[t >= bounds["val"]] = "val"
    split[t >= bounds["test"]] = "test"
    keep = ~in_gap & (t < end)
    stats["dropped_in_gap"] = int(in_gap.sum())

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["id", "family", "company", "company_name", "published_at", "source", "title", "confidence", "label", "text"]
    for name in ("train", "val", "test"):
        part = df[keep & (split == name)].sort_values("published_at")[cols]
        part.to_parquet(out / f"{name}.parquet", index=False)
        stats[name] = {f"{fam}": {"n": int(len(g)), "positive": int(g["label"].sum()), "negative": int((1 - g["label"]).sum())}
                       for fam, g in part.groupby("family")}
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
