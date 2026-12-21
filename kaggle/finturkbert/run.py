"""Kaggle kernel: FinTurkBERT (ff112/FinTurkBERT) on our task.

1. Off-the-shelf: the published 3-class model (0 negative, 1 neutral, 2 positive) applied to our test split
   without training; a pair is predicted positive when p(positive) > p(negative) (neutral is not a class here).
2. Fine-tuned: train_transformer.py with --model ff112/FinTurkBERT on KAP + news, seeds 42/43/44, exactly like
   the BERTurk and FinBERTurk runs (a new 2-class head replaces the 3-class one).
"""
import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "ff112/FinTurkBERT"
OUT = "/kaggle/working/results"
os.makedirs(OUT, exist_ok=True)
data_dir = os.path.dirname(glob.glob("/kaggle/input/**/train.parquet", recursive=True)[0])
script = glob.glob("/kaggle/input/**/train_transformer.py", recursive=True)[0]
device = torch.device("cuda")

# --- 1. off-the-shelf evaluation ---
test = pd.read_parquet(os.path.join(data_dir, "test.parquet"))
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL).to(device).eval()
probs = []
with torch.no_grad():
    for i in range(0, len(test), 64):
        enc = tok(test["text"].iloc[i:i + 64].tolist(), truncation=True, max_length=256, padding=True,
                  return_tensors="pt").to(device)
        probs.append(model(**enc).logits.float().softmax(-1).cpu().numpy())
probs = np.concatenate(probs)
pred = (probs[:, 2] > probs[:, 0]).astype(int)
test.assign(pred=pred, p_pos=probs[:, 2] / (probs[:, 0] + probs[:, 2]), p_neutral=probs[:, 1])[
    ["id", "family", "company", "published_at", "label", "pred", "p_pos", "p_neutral"]
].to_parquet(f"{OUT}/preds_zeroshot_finturkbert.parquet", index=False)
res = {"model": MODEL, "setting": "off-the-shelf (no training on our data)", "test": {}}
for name, g in [("all", test.assign(pred=pred))] + list(test.assign(pred=pred).groupby("family")):
    res["test"][name] = {"n": int(len(g)), "accuracy": round(accuracy_score(g["label"], g["pred"]), 4),
                         "macro_f1": round(f1_score(g["label"], g["pred"], average="macro"), 4),
                         "share_argmax_neutral": round(float((probs[g.index, 1] == probs[g.index].max(1)).mean()), 4)}
json.dump(res, open(f"{OUT}/zeroshot_finturkbert.json", "w"), indent=1)
print("off-the-shelf:", json.dumps(res["test"]), flush=True)
del model
torch.cuda.empty_cache()

# --- 2. fine-tuning, like the BERTurk runs ---
shutil.copy(script, "/kaggle/working/train_transformer.py")
for seed in (42, 43, 44):
    print(f"\n=== fine-tune FinTurkBERT seed {seed}", flush=True)
    subprocess.run([sys.executable, "-u", "/kaggle/working/train_transformer.py", "--data", data_dir,
                    "--train-families", "kap", "news", "--seed", str(seed), "--model", MODEL, "--out", OUT])
print("\n=== ALL DONE", flush=True)
