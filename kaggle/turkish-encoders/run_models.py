"""Kaggle kernel: fine-tune several Turkish encoders with scripts/train_transformer.py (KAP + news, seed 42).

Inputs come from the private Kaggle dataset `dlproject-data` (train/val/test.parquet + train_transformer.py).
Results (metrics JSON, test predictions, log) are written to /kaggle/working/results. A failing model is
logged and skipped so the others still run.
"""
import glob
import os
import shutil
import subprocess
import sys
import time

MODELS = [
    "dbmdz/distilbert-base-turkish-cased",
    "dbmdz/bert-base-turkish-128k-cased",
    "dbmdz/electra-base-turkish-cased-discriminator",
    "dbmdz/convbert-base-turkish-cased",
    "ytu-ce-cosmos/turkish-base-bert-uncased",
    "boun-tabilab/TabiBERT",
]

data_dir = os.path.dirname(glob.glob("/kaggle/input/**/train.parquet", recursive=True)[0])
script = glob.glob("/kaggle/input/**/train_transformer.py", recursive=True)[0]
os.makedirs("/kaggle/working/results", exist_ok=True)
shutil.copy(script, "/kaggle/working/train_transformer.py")
subprocess.run(["nvidia-smi"], check=False)
import torch, transformers  # noqa: E402,E401
print("torch", torch.__version__, "transformers", transformers.__version__, flush=True)

for model in MODELS:
    t0 = time.time()
    print(f"\n=== {model} {time.strftime('%H:%M:%S')}", flush=True)
    r = subprocess.run([sys.executable, "-u", "/kaggle/working/train_transformer.py", "--data", data_dir,
                        "--train-families", "kap", "news", "--seed", "42", "--model", model,
                        "--out", "/kaggle/working/results"])
    print(f"=== {model}: exit {r.returncode}, {(time.time() - t0) / 60:.1f} min", flush=True)
print("\n=== ALL DONE", flush=True)
