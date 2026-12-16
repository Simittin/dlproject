"""Turn FinTreX-format labels into binary (text, company) training pairs.

  python scripts/build_pairs.py \
      --set kap  kap_labeling/input/KAP  kap_labeling/output/KAP \
      --set news data/news_input/girdi/A <llm-etiket>/cikti/A \
      --set news data/news_input/girdi/B <llm-etiket>/cikti/B \
      --out data/pairs.parquet

Each --set is (family, batch folder with NNNNNN.md/.json, label folder with NNNNNN.jsonl). Labels use the
FinTreX schema (kapsam / yon / guven). One labeled item becomes one pair per stock in `yon`:
  kapsam in --scopes (default: hisse), yon > 0 -> positive, yon < 0 -> negative,
  yon == 0 and guven in --drop-confidence (default: dusuk) are dropped; makro / yok never give pairs.
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kap_labeling" / "tools"))
from common import STOCKS  # noqa: E402

BLOCK_RE = re.compile(r"(?ms)^=== (n\d+) ===\n(.*?)(?=^=== n\d+ ===\n|\Z)")
HEADER_RE = re.compile(r"^(kaynak|url): ")


def body(block):
    """Item text without the `kaynak: ... | tarih: ...` and `url:` header lines."""
    lines = block.rstrip("\n").split("\n")
    while lines and HEADER_RE.match(lines[0]):
        lines.pop(0)
    return "\n".join(lines).strip()


def read_set(family, input_dir, label_dir, scopes, drop_conf, stats):
    rows = []
    for label_file in sorted(Path(label_dir).glob("*.jsonl")):
        md = Path(input_dir) / (label_file.stem + ".md")
        index = {i["n"]: i for i in json.loads(md.with_suffix(".json").read_text(encoding="utf-8"))}
        blocks = dict(BLOCK_RE.findall(md.read_text(encoding="utf-8")))
        for line in label_file.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            i = index[r["n"]]
            if i["record_id"] != r["record_id"]:
                sys.exit(f"{label_file}: {r['n']} label/input record id mismatch")
            stats[(family, "items")] += 1
            stats[(family, f"kapsam={r['kapsam']}")] += 1
            if r["kapsam"] not in scopes:
                continue
            if r["guven"] in drop_conf:
                stats[(family, "dropped_low_confidence")] += 1
                continue
            text = body(blocks[r["n"]])
            for code, direction in r["yon"].items():
                if direction == 0:
                    stats[(family, "dropped_direction_0")] += 1
                    continue
                rows.append({
                    "record_id": r["record_id"], "family": family, "source": i.get("source"),
                    "published_at": i.get("published_at"), "event_id": i.get("sid"),
                    "title": i.get("title"), "company": code, "company_name": STOCKS[code],
                    "label": "positive" if direction > 0 else "negative", "direction": direction,
                    "kapsam": r["kapsam"], "guven": r["guven"], "note": r.get("not", ""),
                    "batch": f"{Path(label_dir).name}/{label_file.stem}", "text": text,
                })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", nargs=3, action="append", required=True, metavar=("FAMILY", "INPUT_DIR", "LABEL_DIR"))
    ap.add_argument("--scopes", nargs="+", default=["hisse"], help="kapsam values that give pairs (add sektor to include it)")
    ap.add_argument("--drop-confidence", nargs="*", default=["dusuk"], help="guven values to drop")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    stats, rows = Counter(), []
    for family, input_dir, label_dir in args.set:
        rows += read_set(family, input_dir, label_dir, set(args.scopes), set(args.drop_confidence), stats)
    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)

    for (family, key), n in sorted(stats.items()):
        print(f"{family:>5} {key:<26} {n}")
    if df.empty:
        print("no pairs")
        return
    print(f"\n{len(df)} pairs -> {args.out}")
    print(pd.crosstab(df["family"], df["label"], margins=True).to_string())
    print("\ntop companies:\n" + df["company"].value_counts().head(10).to_string())
    if df["title"].notna().any():
        print("\nKAP pairs by disclosure type:\n" + df[df["family"] == "kap"].groupby(["title", "label"]).size()
              .unstack(fill_value=0).sort_values("positive", ascending=False).head(12).to_string())


if __name__ == "__main__":
    main()
