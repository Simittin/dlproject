# Company-Level Positive/Negative Impact Classification of Turkish Financial News

Deep Learning course project (Akdeniz University, Computer Engineering) — Route 1: own dataset.
Ahmet Melih Bostancıeri, Egemen Çamözü.

We classify whether a Turkish KAP disclosure or news item is **positive or negative for the Borsa Istanbul
company it concerns**. Labels are produced by a large language model; a TF-IDF + logistic regression
baseline is compared with a fine-tuned Turkish transformer encoder (BERTurk), with a chronological
train/validation/test split and a KAP-only vs KAP + news ablation. See [`Dl_Proposal (1).pdf`](Dl_Proposal%20(1).pdf)
for the proposal and [`ROADMAP.md`](ROADMAP.md) for the plan and status.

## Results

Test split 2026-01 – 2026-06, macro-F1 (accuracy); BERTurk mean ± std over 3 seeds. Full table:
[`results/summary.md`](results/summary.md).

| Model | Train data | KAP test (n=877) | News test (n=3,551) | All (n=4,428) |
|---|---|---|---|---|
| TF-IDF + LogReg | KAP | 0.865 (0.901) | 0.492 (0.639) | 0.568 (0.691) |
| TF-IDF + LogReg | KAP + news | 0.863 (0.902) | 0.874 (0.877) | 0.875 (0.882) |
| BERTurk | KAP | 0.918 ± 0.006 (0.937) | 0.837 ± 0.009 (0.847) | 0.852 ± 0.007 (0.865) |
| **BERTurk** | **KAP + news** | **0.927 ± 0.006 (0.945)** | **0.922 ± 0.000 (0.925)** | **0.924 ± 0.001 (0.929)** |

| XLM-R base (1 seed) | KAP | 0.903 (0.926) | 0.830 (0.838) | 0.844 (0.855) |
| XLM-R base (1 seed) | KAP + news | 0.907 (0.929) | 0.904 (0.906) | 0.906 (0.911) |

- The fine-tuned transformer beats the baseline in every setting.
- Adding news to the training data mainly helps on news (0.837 → 0.922 for BERTurk); on KAP the gain is
  within about one standard deviation.
- Trained on KAP only, BERTurk transfers to news far better than the TF-IDF baseline (0.837 vs 0.492).
- The Turkish-specific encoder (BERTurk) beats the multilingual XLM-R base by about 1.8 points macro-F1 overall.

### Error analysis ([`results/error_analysis.md`](results/error_analysis.md))

BERTurk (KAP + news) errs on 7.1 % of test pairs (baseline 11.8 %). Among KAP disclosure types, financial
reports (numeric summaries) have the highest error rate. Many of the most confident "errors" are label or
matching noise rather than model mistakes: basketball results matched to sponsor companies (Türk Telekom,
Anadolu Efes), "Türkiye Sigorta Birliği" matched to Türkiye Sigorta, buyback notices labeled negative.
The model is well calibrated: above 0.95 confidence its error rate is 2.7 %.

### Price validation ([`results/price_validation.md`](results/price_validation.md))

Event study against the BIST 100 (day 0 = first close after publication). For KAP, positive labels are
followed by a higher two-day abnormal return than negative ones (all splits: +0.33 vs −1.38 points,
t = 11.4; no difference on the day before), and BERTurk's test predictions show the same split (+0.36 vs
−0.97, t = 3.7). For news the link is weak: there is already a difference on the day before publication
(stories that report a price move, coarse timestamps), and none on the 2026 test period.

## Data

KAP notifications and news (6 national news sites, 8 Telegram channels, RSS) about 95 Borsa Istanbul
companies, 1 Jan 2023 – 1 Jul 2026 (the news archive starts in Oct 2023). The data is **not** stored in this
repository: news texts are copyrighted and the archives are large.

| Stage | KAP | News |
|---|---|---|
| Raw | 50,520 disclosures | 1,457,094 items |
| In period, cleaned | 13,206 disclosures of 26 news-carrying types | 1,284,783 items |
| With a tracked company | 13,519 (disclosure, company) pairs | 41,293 items |
| After deduplication | — | 39,932 items |
| Labeled (≤ 5 companies per news item) | 13,519 pairs | 51,807 pairs |
| Binary labels kept (not neutral, not low confidence) | 6,271 | 14,392 |
| After removing repeated buyback notices and split gaps | train 4,327 / val 857 / test 877 | train 7,654 / val 3,110 / test 3,551 |

## Labels

Each (item, company) pair is labeled with `labeling/PROMPT.md`: `positive` / `negative` / `neutral` and a
confidence (`high` / `medium` / `low`). Neutral and low-confidence pairs are dropped, so the classifier is
trained on binary labels. The company is assigned by program: the filer (or a related tracked stock) for
KAP, the company named in the text for news.

The full dataset is labeled by **Qwen2.5-14B-Instruct-AWQ** (vLLM on an AWS g6.xlarge). On the first
5,080 KAP pairs it was compared with Claude Sonnet 5.5 (via Claude Code): 3-class agreement 0.650
(Cohen's κ 0.391); where both models give a direction, they agree on it for **96.4 %** of pairs. Qwen calls
more items neutral (mostly daily buyback notices and routine dividends).

## Pipeline

```
# 1. Data
python scripts/prepare_kap.py --kap <kapdata folder> --out labeling/input/KAP
python scripts/prepare_news.py --raw data/raw_news --out data/news
python scripts/prepare_news_batches.py --items data/news/news_items.parquet --out labeling/input/NEWS

# 2. Labels (GPU machine; Claude alternative: labeling/run.py)
python labeling/vllm_label.py input/KAP  --model Qwen/Qwen2.5-14B-Instruct-AWQ
python labeling/vllm_label.py input/NEWS --model Qwen/Qwen2.5-14B-Instruct-AWQ
python labeling/tools/agreement.py labeling/output/KAP labeling/output_qwen2.5-14b-instruct-awq/KAP

# 3. Dataset (binary labels, chronological split)
python scripts/build_dataset.py \
  --set kap  labeling/input/kap_selected.jsonl  labeling/output_qwen2.5-14b-instruct-awq/KAP \
  --set news labeling/input/news_selected.jsonl labeling/output_qwen2.5-14b-instruct-awq/NEWS \
  --out data/dataset

# 4. Models (each with --train-families "kap news" and "kap" for the ablation)
python scripts/baseline.py          --data data/dataset --train-families kap news --out results
python scripts/train_transformer.py --data data/dataset --train-families kap news --seed 42 --out results
python scripts/summarize_results.py --results results

# 5. Analysis (predictions are saved as results/preds_*.parquet, not versioned)
python scripts/error_analysis.py --data data/dataset --main <BERTurk preds> --other results/preds_baseline_kap+news.parquet
python scripts/price_validation.py --prices <daily prices folder> --data data/dataset --preds "results/preds_*.parquet"
```

## Layout

```
scripts/prepare_kap.py            KAP archive -> (disclosure, company) labeling batches
scripts/prepare_news.py           raw news archives -> cleaned, company-matched, deduplicated items
scripts/prepare_news_batches.py   news items -> (news, company) labeling batches
scripts/build_dataset.py          labels + texts -> binary train/val/test (chronological)
scripts/baseline.py               TF-IDF + logistic regression
scripts/train_transformer.py      BERTurk fine-tuning
scripts/summarize_results.py      results/*.json -> results/summary.md
scripts/error_analysis.py         misclassified test pairs by type, source, company, confidence
scripts/price_validation.py       event study: labels/predictions vs abnormal stock returns
labeling/PROMPT.md                labeling instructions given to the LLM
labeling/vllm_label.py            labeling with an open model (vLLM)
labeling/run.py                   labeling with Claude Code (headless)
labeling/tools/                   schema/validator, agreement, status
results/                          per-run metrics (JSON), summary table, training log
ROADMAP.md                        plan and status
```

## Requirements

See `requirements.txt`. Python 3.14 (built-in zstd module for the news archives); a CUDA GPU for labeling
with vLLM and for fine-tuning.
