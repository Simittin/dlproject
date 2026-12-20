"""Are the differences between models real? Paired bootstrap and McNemar tests on the test split.

  python scripts/significance.py \
      --model "TF-IDF=results/preds_baseline_kap+news.parquet" \
      --model "BERTurk=results/rerun_preds/preds_transformer_bert-base-turkish-cased_kap+news_seed42.parquet" \
      --compare BERTurk:TF-IDF --out results

For each model: macro F1 and accuracy with a 95 % bootstrap confidence interval. For each pair A:B (scored on
the same test examples): the difference A - B with a 95 % paired-bootstrap interval and a two-sided bootstrap
p-value, and McNemar's test on per-example correctness (exact binomial for <= 200 discordant pairs, else
chi-square with continuity correction). Reported for all test pairs and per family (kap / news).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def counts(w, y, p):
    """Weighted confusion counts; w is (B, n) bootstrap weights or (n,) ones."""
    return {k: w @ m.astype(float) for k, m in (("tp", (y == 1) & (p == 1)), ("fp", (y == 0) & (p == 1)),
                                                 ("fn", (y == 1) & (p == 0)), ("tn", (y == 0) & (p == 0)))}


def metrics(c):
    f1_pos = 2 * c["tp"] / np.maximum(2 * c["tp"] + c["fp"] + c["fn"], 1e-9)
    f1_neg = 2 * c["tn"] / np.maximum(2 * c["tn"] + c["fn"] + c["fp"], 1e-9)
    acc = (c["tp"] + c["tn"]) / np.maximum(c["tp"] + c["tn"] + c["fp"] + c["fn"], 1e-9)
    return (f1_pos + f1_neg) / 2, acc


def bootstrap_weights(n, b, rng, chunk=500):
    for start in range(0, b, chunk):
        yield rng.multinomial(n, np.full(n, 1 / n), size=min(chunk, b - start)).astype(float)


def mcnemar(a_right, b_right):
    b = int((a_right & ~b_right).sum())   # A right, B wrong
    c = int((~a_right & b_right).sum())   # A wrong, B right
    n = b + c
    if n == 0:
        return b, c, 1.0
    if n <= 200:
        k = min(b, c)
        p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
        return b, c, min(1.0, p)
    chi2 = (abs(b - c) - 1) ** 2 / n
    return b, c, math.erfc(math.sqrt(chi2 / 2))


def fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, metavar="NAME=PREDS.parquet")
    ap.add_argument("--compare", action="append", default=[], metavar="A:B")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    preds = {}
    for spec in args.model:
        name, path = spec.split("=", 1)
        preds[name] = pd.read_parquet(path).set_index("id").sort_index()
    ids = sorted(set.intersection(*(set(p.index) for p in preds.values())))
    ref = next(iter(preds.values())).loc[ids]
    y, fam = ref["label"].to_numpy(), ref["family"].to_numpy()
    P = {k: v.loc[ids, "pred"].to_numpy() for k, v in preds.items()}
    subsets = {"all": np.ones(len(ids), bool), "kap": fam == "kap", "news": fam == "news"}

    report = {"n_test": len(ids), "n_boot": args.n_boot, "models": {}, "comparisons": {}}
    for sub, mask in subsets.items():
        rng = np.random.default_rng(args.seed)
        yy, n = y[mask], int(mask.sum())
        names, pairs = list(P), [tuple(c.split(":")) for c in args.compare]
        point = {k: metrics(counts(np.ones(n), yy, P[k][mask])) for k in names}
        boot = {k: ([], []) for k in names}
        for w in bootstrap_weights(n, args.n_boot, rng):
            for k in names:
                f1, acc = metrics(counts(w, yy, P[k][mask]))
                boot[k][0].append(f1)
                boot[k][1].append(acc)
        boot = {k: (np.concatenate(v[0]), np.concatenate(v[1])) for k, v in boot.items()}
        for k in names:
            report["models"].setdefault(k, {})[sub] = {
                "macro_f1": round(float(point[k][0]), 4), "macro_f1_ci": [round(float(x), 4) for x in np.percentile(boot[k][0], [2.5, 97.5])],
                "accuracy": round(float(point[k][1]), 4), "accuracy_ci": [round(float(x), 4) for x in np.percentile(boot[k][1], [2.5, 97.5])]}
        for a, b in pairs:
            d_f1, d_acc = boot[a][0] - boot[b][0], boot[a][1] - boot[b][1]
            p_boot = min(1.0, 2 * min((d_f1 <= 0).mean(), (d_f1 >= 0).mean()))
            bb, cc, p_mc = mcnemar(P[a][mask] == yy, P[b][mask] == yy)
            report["comparisons"].setdefault(f"{a} vs {b}", {})[sub] = {
                "diff_macro_f1": round(float(point[a][0] - point[b][0]), 4),
                "diff_macro_f1_ci": [round(float(x), 4) for x in np.percentile(d_f1, [2.5, 97.5])],
                "p_bootstrap": float(f"{p_boot:.4g}"),
                "diff_accuracy": round(float(point[a][1] - point[b][1]), 4),
                "diff_accuracy_ci": [round(float(x), 4) for x in np.percentile(d_acc, [2.5, 97.5])],
                "mcnemar_a_right_b_wrong": bb, "mcnemar_a_wrong_b_right": cc, "p_mcnemar": float(f"{p_mc:.4g}")}

    out = Path(args.out)
    (out / "significance.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    lines = ["# Significance tests", "",
             f"Test split, n = {report['n_test']}; {args.n_boot} paired bootstrap resamples; 95 % intervals.", "",
             "## Models: macro-F1 [95 % CI]", "", "| Model | KAP | News | All |", "|---|---|---|---|"]
    for k, r in report["models"].items():
        lines.append(f"| {k} | " + " | ".join(f"{r[s]['macro_f1']:.3f} [{r[s]['macro_f1_ci'][0]:.3f}, {r[s]['macro_f1_ci'][1]:.3f}]"
                                         for s in ("kap", "news", "all")) + " |")
    lines += ["", "## Pairwise: difference in macro-F1 (A − B) [95 % CI], bootstrap p, McNemar p", "",
              "| A vs B | Subset | Δ macro-F1 [95 % CI] | p (bootstrap) | Δ accuracy [95 % CI] | McNemar (A✓B✗ / A✗B✓) | p (McNemar) |",
              "|---|---|---|---|---|---|---|"]
    for k, r in report["comparisons"].items():
        for s in ("kap", "news", "all"):
            c = r[s]
            lines.append(f"| {k} | {s} | {c['diff_macro_f1']:+.3f} [{c['diff_macro_f1_ci'][0]:+.3f}, {c['diff_macro_f1_ci'][1]:+.3f}] | "
                         f"{fmt_p(c['p_bootstrap'])} | {c['diff_accuracy']:+.3f} [{c['diff_accuracy_ci'][0]:+.3f}, {c['diff_accuracy_ci'][1]:+.3f}] | "
                         f"{c['mcnemar_a_right_b_wrong']} / {c['mcnemar_a_wrong_b_right']} | {fmt_p(c['p_mcnemar'])} |")
    (out / "significance.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
