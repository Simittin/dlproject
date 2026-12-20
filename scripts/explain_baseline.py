"""Which word n-grams push the TF-IDF + logistic regression baseline towards positive or negative?

  python scripts/explain_baseline.py --data data/dataset --train-families kap news \
      --C-from results/baseline_kap+news.json --out results/explain_baseline.md

Refits the baseline (same features, the C chosen on validation) and lists the word n-grams with the largest
positive and negative coefficients. Character n-gram features are part of the model but not listed (they
are hard to read). The company-name prefix of the input is excluded from the listing.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labeling" / "tools"))
from baseline import inputs, make_features  # noqa: E402
from common import STOCKS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--train-families", nargs="+", default=["kap", "news"])
    ap.add_argument("--C-from", required=True, help="baseline result JSON with the chosen C")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    c = json.loads(Path(args.C_from).read_text(encoding="utf-8"))["C"]
    train = pd.read_parquet(Path(args.data) / "train.parquet")
    train = train[train["family"].isin(args.train_families)]
    features = make_features()
    X = features.fit_transform(inputs(train))
    model = LogisticRegression(C=c, class_weight="balanced", max_iter=3000).fit(X, train["label"])

    word = features.transformer_list[0][1]
    n_word = len(word.vocabulary_)
    names = np.array(word.get_feature_names_out())
    coef = model.coef_[0][:n_word]
    company_words = {w for name in STOCKS.values() for w in name.lower().replace("(", " ").replace(")", " ").split()}
    keep = np.array([not (set(n.split()) & company_words) for n in names])
    order = np.argsort(coef)
    neg = [i for i in order if keep[i]][: args.top]
    pos = [i for i in order[::-1] if keep[i]][: args.top]

    lines = [f"# Baseline: most influential word n-grams",
             "", f"TF-IDF + logistic regression trained on {' + '.join(args.train_families)} (C = {c}); "
             f"positive coefficient = pushes towards *positive*. Company-name words excluded.", "",
             "| # | towards positive | coef | towards negative | coef |", "|---|---|---|---|---|"]
    for k, (i, j) in enumerate(zip(pos, neg), 1):
        lines.append(f"| {k} | {names[i]} | {coef[i]:+.2f} | {names[j]} | {coef[j]:+.2f} |")
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
