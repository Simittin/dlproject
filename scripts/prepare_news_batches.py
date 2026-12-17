"""Cleaned news items -> (news, company) labeling batches, in the same format as the KAP batches.

  python scripts/prepare_news_batches.py --items data/news/news_items.parquet --out labeling/input/NEWS

Items naming more than --max-companies tracked companies (price lists, market summaries) are skipped:
the company is only mentioned in passing there (proposal: remove irrelevant news). Writes NNNNNN.md /
NNNNNN.json batches and news_selected.jsonl (one line per item with the exact text given to the labeler)
next to the batch folder. The news text stays Turkish.
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labeling" / "tools"))
from common import STOCKS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-companies", type=int, default=5)
    ap.add_argument("--max-chars", type=int, default=60000, help="total text per batch")
    ap.add_argument("--max-items", type=int, default=40, help="items per batch")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if glob.glob(os.path.join(args.out, "*.md")):
        sys.exit(f"{args.out} is not empty; batches are matched to outputs by number, refusing to overwrite")

    df = pd.read_parquet(args.items)
    n_all = len(df)
    df = df[df["companies"].map(len) <= args.max_companies].sort_values(["published_at", "record_id"])
    selected = []
    for r in df.itertuples():
        for company in r.companies:
            selected.append({"record_id": r.record_id, "company": company, "family": r.family, "source": r.source,
                             "published_at": r.published_at.strftime("%Y-%m-%dT%H:%M:%SZ"), "url": r.url,
                             "n_companies": len(r.companies), "text": r.text})

    with open(os.path.join(os.path.dirname(os.path.abspath(args.out)), "news_selected.jsonl"), "w", encoding="utf-8") as f:
        for h in selected:
            f.write(json.dumps(h, ensure_ascii=False) + "\n")

    no, parts, index, size = 0, [], [], 0

    def flush():
        nonlocal no, parts, index, size
        if not index:
            return
        no += 1
        with open(os.path.join(args.out, f"{no:06d}.md"), "w", encoding="utf-8") as f:
            f.write("".join(parts))
        with open(os.path.join(args.out, f"{no:06d}.json"), "w", encoding="utf-8") as f:
            json.dump(index, f, ensure_ascii=False)
        parts, index, size = [], [], 0

    for h in selected:
        if index and (size + len(h["text"]) > args.max_chars or len(index) >= args.max_items):
            flush()
        n = f"n{len(index) + 1:02d}"
        date = h["published_at"][:16].replace("T", " ")
        url = f"url: {h['url']}\n" if h["url"] else ""
        parts.append(f"=== {n} ===\ncompany: {h['company']} ({STOCKS[h['company']]})\n"
                     f"source: {h['source']} ({h['family']}) | date: {date} UTC\n{url}{h['text']}\n\n")
        index.append({"n": n, "record_id": h["record_id"], "company": h["company"],
                      "published_at": h["published_at"], "source": h["source"]})
        size += len(h["text"])
    flush()
    print(f"{n_all} items, {len(df)} with <= {args.max_companies} companies -> {len(selected)} (news, company) "
          f"items in {no} batches -> {args.out}")


if __name__ == "__main__":
    main()
