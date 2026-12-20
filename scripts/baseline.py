"""Baseline (proposal Section IV): TF-IDF features + logistic regression.

  python scripts/baseline.py --data data/dataset --train-families kap news --out results
  python scripts/baseline.py --data data/dataset --train-families kap      --out results   # ablation: KAP only

Input text is "{company name} | {text}" so the same item can be classified per company. Word (1-2) and
character (3-5) n-gram TF-IDF, logistic regression with balanced class weights; C is picked on the
validation macro F1. Reports accuracy and macro F1 (plus per-class scores and the confusion matrix) on the
test split, overall and per family (kap / news).
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import FeatureUnion


def inputs(df):
    return (df["company_name"] + " | " + df["text"]).tolist()


def make_features():
    """Word (1-2) + character (3-5) n-gram TF-IDF, shared with explain_baseline.py."""
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=200_000, sublinear_tf=True)),
    ])


def scores(y, p):
    return {"n": int(len(y)), "accuracy": round(accuracy_score(y, p), 4),
            "macro_f1": round(f1_score(y, p, average="macro"), 4),
            "per_class": classification_report(y, p, labels=[0, 1], target_names=["negative", "positive"],
                                               output_dict=True, zero_division=0),
            "confusion_matrix [[tn, fp], [fn, tp]]": confusion_matrix(y, p, labels=[0, 1]).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with train/val/test.parquet")
    ap.add_argument("--train-families", nargs="+", default=["kap", "news"])
    ap.add_argument("--C", nargs="+", type=float, default=[0.25, 1.0, 4.0, 16.0, 64.0])
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    d = {s: pd.read_parquet(Path(args.data) / f"{s}.parquet") for s in ("train", "val", "test")}
    train = d["train"][d["train"]["family"].isin(args.train_families)]
    val = d["val"][d["val"]["family"].isin(args.train_families)]
    print(f"train {len(train)} ({train['label'].mean():.2%} positive), val {len(val)}, test {len(d['test'])}")

    features = make_features()
    X_train = features.fit_transform(inputs(train))
    best = None
    for c in args.C:
        model = LogisticRegression(C=c, class_weight="balanced", max_iter=3000)
        model.fit(X_train, train["label"])
        f1 = f1_score(val["label"], model.predict(features.transform(inputs(val))), average="macro") if len(val) else 0.0
        print(f"C={c}: val macro F1 {f1:.4f}")
        if best is None or f1 > best[0]:
            best = (f1, c, model)
    f1, c, model = best

    result = {"model": "tfidf+logreg", "train_families": args.train_families, "C": c, "val_macro_f1": round(f1, 4),
              "test": {}}
    test = d["test"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if len(test):
        X_test = features.transform(inputs(test))
        pred = model.predict(X_test)
        test.assign(pred=pred, p_pos=model.predict_proba(X_test)[:, 1])[
            ["id", "family", "company", "published_at", "label", "pred", "p_pos"]
        ].to_parquet(out / f"preds_baseline_{'+'.join(args.train_families)}.parquet", index=False)
        result["test"]["all"] = scores(test["label"], pred)
        for fam, g in test.assign(pred=pred).groupby("family"):
            result["test"][fam] = scores(g["label"], g["pred"])
        for k, v in result["test"].items():
            print(f"test {k:>4}: n={v['n']} accuracy={v['accuracy']} macro_f1={v['macro_f1']}")
    path = out / f"baseline_{'+'.join(args.train_families)}.json"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
