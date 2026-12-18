"""Unlabeled financial text for domain-adaptive pretraining (FinBERT-style) of a Turkish BERT.

  python scripts/build_mlm_corpus.py --raw data/raw_news --kap labeling/input/kap_selected.jsonl \
      --items data/news/news_items.parquet --out data/mlm_corpus/corpus.txt

Only text published before --cutoff (default 2025-07-01, the start of the validation period) is used, so
nothing from the validation or test periods is seen during pretraining. Sources:
  - KAP disclosure texts (one per disclosure)
  - news items that name a tracked company
  - finance news: site articles whose URL is in an economy/finance/markets section, all of Bloomberg HT
    and ekonomim, and the finance Telegram channels
Exact duplicates are removed. Output: one document per line (newlines inside a document become spaces).
"""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_news import item_from, norm, records  # noqa: E402

FINANCE_URL = re.compile(r"(ekonomi|finans|borsa|piyasa|para-|/para/|bloomberght\.com|ekonomim\.com)", re.I)
FINANCE_CHANNELS = {"Para Ajansı", "BPT Finans", "gdh finans", "Ekonomi • Son Dakika"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--kap", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cutoff", default="2025-07-01", help="exclusive; start of the validation period")
    ap.add_argument("--min-chars", type=int, default=200)
    ap.add_argument("--max-chars", type=int, default=4000, help="longer documents are cut")
    args = ap.parse_args()

    seen, stats = set(), Counter()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def emit(f, text, source):
        text = re.sub(r"\s+", " ", text).strip()[:args.max_chars]
        if len(text) < args.min_chars:
            stats[f"{source}:too_short"] += 1
            return
        h = hashlib.sha1(norm(text[:1000]).encode("utf-8")).digest()
        if h in seen:
            stats[f"{source}:duplicate"] += 1
            return
        seen.add(h)
        f.write(text + "\n")
        stats[f"{source}:kept"] += 1
        stats["chars"] += len(text)

    with open(out, "w", encoding="utf-8") as f:
        kap_done = set()
        for line in open(args.kap, encoding="utf-8"):
            r = json.loads(line)
            if r["published_at"][:10] >= args.cutoff or r["record_id"] in kap_done:
                continue
            kap_done.add(r["record_id"])
            emit(f, r["text"], "kap")
        items = pd.read_parquet(args.items)
        for r in items[items["published_at"] < pd.Timestamp(args.cutoff, tz="UTC")].itertuples():
            emit(f, r.text, "company_news")
        for family, _, rec in records(args.raw):
            it = item_from(family, rec)
            if not it["published_at"] or it["published_at"][:10] >= args.cutoff:
                continue
            finance = (it["source"] in FINANCE_CHANNELS or family == "rss"
                       or (family == "site" and FINANCE_URL.search(it["url"] or "")))
            if finance:
                emit(f, it["text"], f"finance_{family}")
    stats_out = {k: v for k, v in sorted(stats.items())}
    (out.parent / "corpus_stats.json").write_text(json.dumps(stats_out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(stats_out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
