"""Merge all finished batches into one file: labels.jsonl (one line per record) + summary.

  python tools/merge.py [--sets KAP]

Uses the same keys as FinTreX etiketler.jsonl (katman, ay, kaynak, kapsam, hisseler, yon, guven, not)
so KAP and news labels can be concatenated directly; title and stock_codes are extra KAP fields.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import ALL, INPUT, OUTPUT, ROOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["KAP"])
    ap.add_argument("--out", default=str(ROOT / "labels.jsonl"))
    args = ap.parse_args()
    counts, n = Counter(), 0
    with open(args.out, "w", encoding="utf-8") as f:
        for batch_set in args.sets:
            for result in sorted((OUTPUT / batch_set).glob("*.jsonl")):
                index = {i["n"]: i for i in json.loads((INPUT / batch_set / (result.stem + ".json")).read_text(encoding="utf-8"))}
                for line in result.read_text(encoding="utf-8").splitlines():
                    r = json.loads(line)
                    i = index[r["n"]]
                    f.write(json.dumps({
                        "record_id": r["record_id"], "katman": batch_set, "ay": (i.get("published_at") or "")[:7],
                        "published_at": i.get("published_at"), "kaynak": i.get("source"), "kapsam": r["kapsam"],
                        "hisseler": [k for k in r["yon"] if k != ALL], "yon": r["yon"], "guven": r["guven"],
                        "not": r.get("not", ""), "batch": f"{batch_set}/{result.stem}",
                        "title": i.get("title"), "stock_codes": i.get("stock_codes")}, ensure_ascii=False) + "\n")
                    counts[r["kapsam"]] += 1
                    n += 1
    print(f"{n} labels -> {args.out}")
    print(dict(counts))


if __name__ == "__main__":
    main()
