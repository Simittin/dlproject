"""Kaggle kernel: fine-tune BERTurk (KAP + news, seed 42), save it, and explain selected test predictions
with Integrated Gradients.

Attribution target: logit(positive) - logit(negative). Baseline input: [PAD] embeddings at every position
except [CLS]/[SEP]; 64 interpolation steps. Word-piece scores are summed into words. The completeness gap
(sum of attributions vs. target(x) - target(baseline)) is reported as a check.
"""
import glob
import json
import os
import shutil
import subprocess
import sys

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

EXAMPLES = [
    "kap:1561055|ASELS", "kap:1617478|THYAO", "kap:1548079|ANHYT",      # correct positive
    "kap:1603738|ALBRK", "kap:1566624|PETKM", "kap:1561345|ODAS",       # correct negative
    "kap:1564747|ECZYT", "kap:1560558|KARSN",                           # model errors
    "kap:1616476|LOGO",                                                 # LLM label error (buyback labeled negative)
]
MODEL_DIR, MAX_LEN = "/kaggle/working/model", 256


def target(logits):
    return logits[:, 1] - logits[:, 0]


def attribute(model, tok, company_name, text, device, steps=64, chunk=16):
    """Integrated Gradients over input embeddings; returns (p_pos, target, completeness gap, words)."""
    emb = model.get_input_embeddings()
    enc = tok(company_name, text, truncation="only_second", max_length=MAX_LEN, return_tensors="pt").to(device)
    ids = enc["input_ids"]
    extra = {"attention_mask": enc["attention_mask"]}
    if "token_type_ids" in enc:
        extra["token_type_ids"] = enc["token_type_ids"]
    with torch.no_grad():
        x = emb(ids)
        special = (ids == tok.cls_token_id) | (ids == tok.sep_token_id)
        x0 = emb(torch.where(special, ids, torch.full_like(ids, tok.pad_token_id)))
        logits = model(input_ids=ids, **extra).logits
        f_x, f_x0 = target(logits).item(), target(model(inputs_embeds=x0, **extra).logits).item()
    grads = torch.zeros_like(x)
    for part in torch.arange(1, steps + 1, device=device).split(chunk):
        xi = (x0 + (part.float() / steps).view(-1, 1, 1) * (x - x0)).detach().requires_grad_(True)
        rep = {k: v.repeat(len(part), 1) for k, v in extra.items()}
        target(model(inputs_embeds=xi, **rep).logits).sum().backward()
        grads += xi.grad.sum(0, keepdim=True)
    attr = ((x - x0) * grads / steps).sum(-1)[0].detach().cpu()
    seg = (enc["token_type_ids"][0].cpu().tolist() if "token_type_ids" in enc else [0] * ids.shape[1])
    words = []
    for t_, a, s in zip(tok.convert_ids_to_tokens(ids[0]), attr.tolist(), seg):
        if t_ in (tok.cls_token, tok.sep_token):
            continue
        if t_.startswith("##") and words and words[-1]["segment"] == s:
            words[-1]["word"] += t_[2:]
            words[-1]["score"] += a
        else:
            words.append({"word": t_, "score": a, "segment": s})
    p_pos = logits.softmax(-1)[0, 1].item()
    return p_pos, f_x, f_x - f_x0 - float(attr.sum()), words


def main():
    data_dir = os.path.dirname(glob.glob("/kaggle/input/**/train.parquet", recursive=True)[0])
    script = glob.glob("/kaggle/input/**/train_transformer.py", recursive=True)[0]
    shutil.copy(script, "/kaggle/working/train_transformer.py")
    r = subprocess.run([sys.executable, "-u", "/kaggle/working/train_transformer.py", "--data", data_dir,
                        "--train-families", "kap", "news", "--seed", "42", "--out", "/kaggle/working/results",
                        "--save-model", MODEL_DIR])
    assert r.returncode == 0, "training failed"

    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device).eval()
    test = pd.read_parquet(os.path.join(data_dir, "test.parquet")).set_index("id")
    out = []
    for ex in EXAMPLES:
        row = test.loc[ex]
        p_pos, f_x, gap, words = attribute(model, tok, row["company_name"], row["text"], device)
        out.append({"id": ex, "company": row["company"], "title": row["title"], "label": int(row["label"]),
                    "pred": int(p_pos >= 0.5), "p_pos": round(p_pos, 4), "target": round(f_x, 4),
                    "completeness_gap": round(gap, 4), "words": words})
        print(ex, "label", int(row["label"]), "p_pos", round(p_pos, 3), "gap", round(gap, 4), flush=True)
    os.makedirs("/kaggle/working/results", exist_ok=True)
    json.dump(out, open("/kaggle/working/results/attributions_berturk.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("=== ALL DONE", flush=True)


if __name__ == "__main__":
    main()
