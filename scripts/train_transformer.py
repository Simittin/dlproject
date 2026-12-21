"""Proposed model (proposal Section IV): a pre-trained Turkish transformer encoder fine-tuned for binary
(positive/negative) classification.

  python scripts/train_transformer.py --data data/dataset --train-families kap news --out results
  python scripts/train_transformer.py --data data/dataset --train-families kap      --out results   # ablation

The input is a sentence pair: (company name, text), so the encoder sees which company the label is about.
Class-weighted cross-entropy (classes are imbalanced), the epoch with the best validation macro F1 is kept,
then accuracy and macro F1 are reported on the test split, overall and per family (kap / news).
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup


def encode(tok, df, max_len):
    enc = tok(df["company_name"].tolist(), df["text"].tolist(), truncation="only_second", max_length=max_len)
    return [{"input_ids": i, "attention_mask": a, "labels": int(y)}
            for i, a, y in zip(enc["input_ids"], enc["attention_mask"], df["label"])]


def collate(tok):
    def f(batch):
        # copy, never mutate: the same example dicts are reused every epoch
        labels = torch.tensor([b["labels"] for b in batch])
        out = tok.pad([{k: v for k, v in b.items() if k != "labels"} for b in batch], return_tensors="pt")
        out["labels"] = labels
        return out
    return f


def amp_dtype(device):
    """bfloat16 where the GPU supports it (A10G, L4), else float16 with loss scaling (T4)."""
    return torch.bfloat16 if device.type != "cuda" or torch.cuda.is_bf16_supported() else torch.float16


@torch.no_grad()
def predict_proba(model, loader, device):
    """Probability of the positive class for every example, in loader order."""
    model.eval()
    probs = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        with torch.autocast(device_type=device.type, dtype=amp_dtype(device), enabled=device.type == "cuda"):
            probs.append(model(**batch).logits.float().softmax(-1)[:, 1].cpu())
    return torch.cat(probs).numpy()


def predict(model, loader, device):
    return (predict_proba(model, loader, device) >= 0.5).astype(int)


def scores(y, p):
    return {"n": int(len(y)), "accuracy": round(accuracy_score(y, p), 4),
            "macro_f1": round(f1_score(y, p, average="macro"), 4),
            "per_class": classification_report(y, p, labels=[0, 1], target_names=["negative", "positive"],
                                               output_dict=True, zero_division=0),
            "confusion_matrix [[tn, fp], [fn, tp]]": confusion_matrix(y, p, labels=[0, 1]).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--train-families", nargs="+", default=["kap", "news"])
    ap.add_argument("--model", default="dbmdz/bert-base-turkish-cased")
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="use only N examples per split (smoke test)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--save-model", default=None, help="folder to save the fine-tuned model and tokenizer")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = {s: pd.read_parquet(Path(args.data) / f"{s}.parquet") for s in ("train", "val", "test")}
    d["train"] = d["train"][d["train"]["family"].isin(args.train_families)]
    d["val"] = d["val"][d["val"]["family"].isin(args.train_families)]
    if args.limit:
        d = {k: v.head(args.limit) for k, v in d.items()}
    print({k: len(v) for k, v in d.items()}, "device", device, flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    # ignore_mismatched_sizes: checkpoints that already carry a classifier with another label count
    # (e.g. FinTurkBERT, 3 classes) get a fresh 2-class head
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2,
                                                               ignore_mismatched_sizes=True).to(device)
    loaders = {s: DataLoader(encode(tok, d[s], args.max_len), batch_size=args.batch_size, shuffle=(s == "train"),
                             collate_fn=collate(tok)) for s in d}
    counts = np.bincount(d["train"]["label"], minlength=2)
    weights = torch.tensor(counts.sum() / (2 * np.maximum(counts, 1)), dtype=torch.float, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = len(loaders["train"]) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype(device) == torch.float16)

    best_f1, best_state, history = -1.0, None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for batch in loaders["train"]:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            with torch.autocast(device_type=device.type, dtype=amp_dtype(device), enabled=device.type == "cuda"):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), labels)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad()
            total += loss.item()
        val_f1 = f1_score(d["val"]["label"], predict(model, loaders["val"], device), average="macro") if len(d["val"]) else 0.0
        history.append({"epoch": epoch, "train_loss": round(total / len(loaders["train"]), 4),
                        "val_macro_f1": round(val_f1, 4), "secs": round(time.time() - t0)})
        print(history[-1], flush=True)
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    if args.save_model:
        model.save_pretrained(args.save_model)
        tok.save_pretrained(args.save_model)

    result = {"model": args.model, "train_families": args.train_families, "max_len": args.max_len,
              "lr": args.lr, "epochs": args.epochs, "seed": args.seed, "history": history,
              "val_macro_f1": round(best_f1, 4), "test": {}}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = args.model.split("/")[-1]
    name = f"{tag}_{'+'.join(args.train_families)}_seed{args.seed}"
    if len(d["test"]):
        p_pos = predict_proba(model, loaders["test"], device)
        pred = (p_pos >= 0.5).astype(int)
        d["test"].assign(pred=pred, p_pos=p_pos)[["id", "family", "company", "published_at", "label", "pred", "p_pos"]] \
            .to_parquet(out / f"preds_transformer_{name}.parquet", index=False)
        result["test"]["all"] = scores(d["test"]["label"], pred)
        for fam, g in d["test"].assign(pred=pred).groupby("family"):
            result["test"][fam] = scores(g["label"], g["pred"])
        for k, v in result["test"].items():
            print(f"test {k:>4}: n={v['n']} accuracy={v['accuracy']} macro_f1={v['macro_f1']}", flush=True)
    path = out / f"transformer_{name}.json"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
