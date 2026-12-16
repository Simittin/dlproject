# Company-Level Positive/Negative Impact Classification of Turkish Financial News

Deep Learning course project (Akdeniz University, Computer Engineering) — Route 1: own dataset.
Ahmet Melih Bostancıeri, Egemen Çamözü.

We classify whether a Turkish KAP disclosure or news item is **positive or negative for the Borsa Istanbul
company it concerns**. Labels are produced by a large language model; we compare a TF-IDF + logistic
regression baseline with a fine-tuned Turkish transformer encoder. See [`Dl_Proposal (1).pdf`](Dl_Proposal%20(1).pdf)
for the proposal and [`ROADMAP.md`](ROADMAP.md) for the plan and status.

## Data

KAP notifications and news (news sites and Telegram channels) about 95 Borsa Istanbul companies,
1 Jan 2023 – 1 Jul 2026. The data is **not** stored in this repository: news texts are copyrighted and the
archives are large. Only code, the labeling prompt and small derived files are versioned.

## Labels

Each (item, company) pair is labeled by an LLM (Claude, via Claude Code) with `labeling/PROMPT.md`:
`positive` / `negative` / `neutral` and a confidence (`high` / `medium` / `low`). Neutral and
low-confidence pairs are dropped, so the classifier is trained on binary positive/negative labels.
The company is assigned programmatically: the filer (or a related tracked stock) for KAP, the company named
in the text for news.

## Pipeline

```
python scripts/prepare_kap.py --kap <kapdata folder> --out labeling/input/KAP   # KAP -> (disclosure, company) batches
python labeling/run.py input/KAP --parallel 2                                   # LLM labeling, resumable
python labeling/tools/status.py                                                 # progress and label distribution
```

News cleaning/deduplication, the chronological split, the baseline, the transformer and the evaluation
(including the KAP-only vs KAP + news ablation) are tracked in `ROADMAP.md`.

## Layout

```
scripts/prepare_kap.py     KAP archive -> labeling batches (+ kap_selected.jsonl with the exact texts)
labeling/PROMPT.md         labeling instructions given to the LLM
labeling/run.py            batch labeler (Claude Code headless), validator in labeling/tools/
ROADMAP.md                 plan, status, open questions
```

## Requirements

Python 3.10+ (3.14 for the built-in zstd module), `pandas`, `pyarrow`; Claude Code (`claude` CLI) for
labeling. Training requirements will be added with the model code.
