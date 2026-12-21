"""Collect results/*.json into one Markdown table (mean ± std over seeds) -> results/summary.md.

  python scripts/summarize_results.py --results results
"""
import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

PARTS = [("kap", "KAP test"), ("news", "News test"), ("all", "All")]


def fmt(vals):
    m = st.mean(vals)
    return f"{m:.3f} ± {st.stdev(vals):.3f}" if len(vals) > 1 else f"{m:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    runs = defaultdict(list)
    names = {"tfidf+logreg": "TF-IDF + LogReg", "dbmdz/bert-base-turkish-cased": "BERTurk (dbmdz/bert-base-turkish-cased)",
             "FacebookAI/xlm-roberta-base": "XLM-R (FacebookAI/xlm-roberta-base)",
             "/kaggle/working/finberturk": "FinBERTurk (ours: BERTurk + domain-adaptive pretraining)",
             "ff112/FinTurkBERT": "FinTurkBERT (ff112/FinTurkBERT, fine-tuned)"}
    files = sorted(Path(args.results).glob("baseline_*.json")) + sorted(Path(args.results).glob("transformer_*.json"))
    for f in files:
        r = json.loads(f.read_text(encoding="utf-8"))
        name = names.get(r["model"], r["model"])
        runs[(name, " + ".join(r["train_families"]).replace("kap", "KAP").replace("news", "news"))].append(r)

    first = next(iter(runs.values()))[0]["test"]
    header = "| Model | Train data | Runs | " + " | ".join(f"{label} (n={first[p]['n']}) macro-F1 | acc"
                                                         for p, label in PARTS) + " |"
    lines = [header, "|" + "---|" * (3 + 2 * len(PARTS))]
    order = {n: i for i, n in enumerate(names.values())}
    for (name, train), rs in sorted(runs.items(), key=lambda kv: (order.get(kv[0][0], 99), len(kv[0][1]))):
        cells = []
        for p, _ in PARTS:
            cells += [fmt([r["test"][p]["macro_f1"] for r in rs]), fmt([r["test"][p]["accuracy"] for r in rs])]
        seeds = ", ".join(str(r["seed"]) for r in rs if "seed" in r) or "-"
        lines.append(f"| {name} | {train} | {len(rs)} (seeds {seeds}) | " + " | ".join(cells) + " |")
    text = ("# Test results\n\nMacro-F1 and accuracy on the chronological test split (2026-01 – 2026-06); "
            "mean ± std over seeds.\n\n" + "\n".join(lines) + "\n")
    out = Path(args.results) / "summary.md"
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
