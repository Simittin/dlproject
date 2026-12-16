"""Compare two label sets on the (record_id, company) pairs they share.

  python labeling/tools/agreement.py labeling/output/KAP labeling/output_qwen2.5-14b-instruct-awq/KAP

The first folder is the reference (e.g. Claude Sonnet via run.py), the second the candidate (e.g. an open
model via vllm_label.py). Reports the 3-class confusion matrix, accuracy and Cohen's kappa, and the
agreement on the binary training labels (pairs that both keep: not neutral, not low confidence).
"""
import argparse
import json
from collections import Counter
from pathlib import Path

CLASSES = ["positive", "negative", "neutral"]


def load(folder):
    out = {}
    for f in sorted(Path(folder).glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            out[(r["record_id"], r["company"])] = r
    return out


def kappa(pairs):
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(ca[c] * cb[c] for c in CLASSES) / (n * n)
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def binary(r):
    return None if r["label"] == "neutral" or r["confidence"] == "low" else r["label"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reference")
    ap.add_argument("candidate")
    args = ap.parse_args()
    ref, cand = load(args.reference), load(args.candidate)
    keys = sorted(set(ref) & set(cand))
    if not keys:
        print("no shared pairs")
        return
    invalid = sum(cand[k].get("invalid", False) for k in keys)
    pairs = [(ref[k]["label"], cand[k]["label"]) for k in keys]
    print(f"shared pairs: {len(keys)} (candidate invalid outputs: {invalid})")
    print(f"3-class accuracy: {sum(a == b for a, b in pairs) / len(pairs):.3f}   Cohen's kappa: {kappa(pairs):.3f}")
    print("\nrows = reference, columns = candidate")
    print(f"{'':>10}" + "".join(f"{c:>10}" for c in CLASSES))
    cm = Counter(pairs)
    for a in CLASSES:
        print(f"{a:>10}" + "".join(f"{cm[(a, b)]:>10}" for b in CLASSES))
    both = [(binary(ref[k]), binary(cand[k])) for k in keys]
    kept = [(a, b) for a, b in both if a and b]
    only_ref = sum(1 for a, b in both if a and not b)
    only_cand = sum(1 for a, b in both if b and not a)
    if kept:
        flips = sum(a != b for a, b in kept)
        print(f"\nbinary labels kept by both: {len(kept)}, same direction: {1 - flips / len(kept):.3f} "
              f"(opposite: {flips}); kept only by reference: {only_ref}, only by candidate: {only_cand}")


if __name__ == "__main__":
    main()
