# Company-Level Positive/Negative Impact Classification of Turkish Financial News

Deep Learning course project (Akdeniz University, Computer Engineering) — Route 1: own dataset.
Ahmet Melih Bostancıeri, Egemen Çamözü.

We classify whether a Turkish KAP disclosure or news item is **positive or negative for the Borsa Istanbul
company it concerns**, using labels produced by a large language model, a TF-IDF + logistic regression
baseline, and a fine-tuned Turkish transformer encoder (BERTurk). See [`Dl_Proposal (1).pdf`](Dl_Proposal%20(1).pdf)
for the proposal and [`ROADMAP.md`](ROADMAP.md) for the plan and current status.

## Data

| Source | Size | Period | Where |
|---|---|---|---|
| KAP disclosures (95 tracked stocks) | 50,520 raw → 14,239 kept | 2023-01 → 2026-10 | raw archive outside this repo; batches built by `scripts/prepare_kap.py` |
| News (6 national news sites, 8 Telegram channels, RSS) | 1.46M raw → 1.31M after dedup → 248,811 candidates | 2023-10 → 2026-10 | private FinTreX release (not in this repo) |

The data is **not** stored here: news texts are copyrighted and the archives are large. Only code, labeling
configuration and small derived files are versioned.

## Labels

Each item is labeled with Claude Code under the FinTreX rules: a scope (`kapsam`: stock / sector / macro /
none), a direction per affected stock (`yon`, −2…+2) and a confidence (`guven`). The KAP labels are produced
with exactly the same prompt, schema and model as the news labels (`kap_labeling/`).

Our training example is a **(text, company)** pair: stock-scope labels with direction > 0 are *positive*,
< 0 *negative*; direction 0, macro/none scope and low-confidence labels are dropped.

## Pipeline

```
python scripts/prepare_kap.py --kap <kapdata folder> --out kap_labeling/input/KAP   # KAP disclosures -> labeling batches
python kap_labeling/run.py input/KAP --parallel 2                                   # label KAP with Claude Code
python scripts/build_pairs.py --set kap kap_labeling/input/KAP kap_labeling/output/KAP \
                              --set news <news batches> <news labels> --out data/pairs.parquet
```

Next steps (chronological split, baseline, BERTurk fine-tuning on AWS, evaluation and the KAP-only vs
KAP + news ablation) are tracked in `ROADMAP.md`.

## Layout

```
scripts/prepare_kap.py     KAP archive -> labeling batches (+ kap_selected.jsonl with the exact texts)
scripts/build_pairs.py     labels -> binary (text, company) pairs
kap_labeling/              KAP labeling runner, validator and tools (port of FinTreX llm-etiket)
ROADMAP.md                 plan, status, open questions
```

## Requirements

Python 3.10+, `pandas`, `pyarrow`; Claude Code (`claude` CLI) for labeling. Training requirements will be
added with the model code.
