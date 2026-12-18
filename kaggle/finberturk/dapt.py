"""Kaggle kernel: domain-adaptive pretraining of BERTurk on our financial corpus, then fine-tuning.

1. Continue masked-language-model pretraining of dbmdz/bert-base-turkish-cased on corpus.txt (KAP
   disclosures + finance news published before the validation period), 128-token blocks, 15 % masking,
   for a fixed time budget (the step count is set from the measured speed of the first steps).
2. Save the adapted encoder ("FinBERTurk") to /kaggle/working/finberturk.
3. Fine-tune it with train_transformer.py on KAP + news, seeds 42/43/44, like the BERTurk baseline runs.
"""
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
from transformers import (AutoModelForMaskedLM, AutoTokenizer, DataCollatorForLanguageModeling,
                          get_linear_schedule_with_warmup)

BASE = "dbmdz/bert-base-turkish-cased"
BUDGET_HOURS = float(os.environ.get("DAPT_HOURS", "6.0"))
BLOCK, BATCH, LR, WARMUP = 128, 64, 5e-5, 0.06
OUT = "/kaggle/working/finberturk"
t_start = time.time()

corpus = glob.glob("/kaggle/input/**/corpus.txt", recursive=True)[0]
data_dir = os.path.dirname(glob.glob("/kaggle/input/**/train.parquet", recursive=True)[0])
script = glob.glob("/kaggle/input/**/train_transformer.py", recursive=True)[0]
device = torch.device("cuda")
bf16 = torch.cuda.is_bf16_supported()
print("gpu", torch.cuda.get_device_name(0), "bf16", bf16, "torch", torch.__version__, flush=True)

# --- tokenize the corpus into 128-token blocks ([CLS] 126 tokens [SEP]) ---
tok = AutoTokenizer.from_pretrained(BASE)
ids, lines = [], []
with open(corpus, encoding="utf-8") as f:
    for line in f:
        lines.append(line.strip())
        if len(lines) == 2000:
            ids.extend(x for seq in tok(lines, add_special_tokens=False)["input_ids"] for x in seq + [tok.sep_token_id])
            lines = []
if lines:
    ids.extend(x for seq in tok(lines, add_special_tokens=False)["input_ids"] for x in seq + [tok.sep_token_id])
ids = np.array(ids, dtype=np.int32)
n_blocks = len(ids) // (BLOCK - 2)
blocks = ids[: n_blocks * (BLOCK - 2)].reshape(n_blocks, BLOCK - 2)
blocks = np.concatenate([np.full((n_blocks, 1), tok.cls_token_id), blocks, np.full((n_blocks, 1), tok.sep_token_id)], axis=1)
print(f"corpus: {len(ids) / 1e6:.1f} M tokens, {n_blocks} blocks, tokenized in {(time.time() - t_start) / 60:.1f} min", flush=True)

# --- masked-language-model training for a time budget ---
model = AutoModelForMaskedLM.from_pretrained(BASE).to(device)
collator = DataCollatorForLanguageModeling(tok, mlm_probability=0.15)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
scaler = torch.amp.GradScaler("cuda", enabled=not bf16)
dtype = torch.bfloat16 if bf16 else torch.float16
rng = np.random.default_rng(42)
order = rng.permutation(n_blocks)


def batches():
    while True:
        for i in range(0, n_blocks - BATCH + 1, BATCH):
            yield collator([{"input_ids": torch.tensor(b, dtype=torch.long)} for b in blocks[order[i:i + BATCH]]])


def step(batch):
    batch = {k: v.to(device) for k, v in batch.items()}
    with torch.autocast("cuda", dtype=dtype):
        loss = model(**batch).loss
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt); scaler.update(); opt.zero_grad()
    return loss.item()


model.train()
it = batches()
probe_steps, t0 = 30, time.time()
for _ in range(probe_steps):          # constant small LR while measuring speed
    for g in opt.param_groups:
        g["lr"] = LR * 0.1
    step(next(it))
sec_per_step = (time.time() - t0) / probe_steps
total_steps = int(BUDGET_HOURS * 3600 / sec_per_step)
epochs = total_steps * BATCH / n_blocks
print(f"{sec_per_step:.3f} s/step -> {total_steps} steps in {BUDGET_HOURS} h ({epochs:.2f} epochs)", flush=True)
sched = get_linear_schedule_with_warmup(opt, int(WARMUP * total_steps), total_steps)
for g in opt.param_groups:
    g["lr"] = LR
log, running = [], 0.0
for s in range(1, total_steps + 1):
    running += step(next(it))
    sched.step()
    if s % 500 == 0 or s == total_steps:
        log.append({"step": s, "loss": round(running / (500 if s % 500 == 0 else s % 500), 4),
                    "hours": round((time.time() - t_start) / 3600, 2)})
        print(log[-1], flush=True)
        running = 0.0

os.makedirs(OUT, exist_ok=True)
model.save_pretrained(OUT)
tok.save_pretrained(OUT)
json.dump({"base": BASE, "tokens_million": round(len(ids) / 1e6, 1), "blocks": int(n_blocks), "block": BLOCK,
           "batch": BATCH, "lr": LR, "steps": total_steps, "epochs": round(epochs, 2), "log": log},
          open(f"{OUT}/dapt_info.json", "w"), indent=1)
print(f"saved {OUT} after {(time.time() - t_start) / 3600:.2f} h", flush=True)
del model, opt
torch.cuda.empty_cache()

# --- fine-tune the adapted encoder exactly like the BERTurk runs ---
shutil.copy(script, "/kaggle/working/train_transformer.py")
os.makedirs("/kaggle/working/results", exist_ok=True)
for seed in (42, 43, 44):
    print(f"\n=== fine-tune FinBERTurk seed {seed} {time.strftime('%H:%M:%S')}", flush=True)
    subprocess.run([sys.executable, "-u", "/kaggle/working/train_transformer.py", "--data", data_dir,
                    "--train-families", "kap", "news", "--seed", str(seed), "--model", OUT,
                    "--out", "/kaggle/working/results"])
print(f"\n=== ALL DONE after {(time.time() - t_start) / 3600:.2f} h", flush=True)
