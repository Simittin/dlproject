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
| FinBERTurk (ours, 3 seeds) | KAP + news | 0.931 ± 0.005 (0.948) | 0.920 ± 0.002 (0.923) | 0.923 ± 0.002 (0.928) |
| FinTurkBERT (fine-tuned, 3 seeds) | KAP + news | 0.940 ± 0.004 (0.955) | 0.918 ± 0.002 (0.921) | 0.923 ± 0.001 (0.928) |
| FinTurkBERT (off-the-shelf, no training on our data) | — | 0.685 (0.814) | 0.835 (0.848) | 0.818 (0.841) |

- The fine-tuned transformer beats the baseline in every setting.
- Adding news to the training data mainly helps on news (0.837 → 0.922 for BERTurk); on KAP the gain is
  within about one standard deviation.
- Trained on KAP only, BERTurk transfers to news far better than the TF-IDF baseline (0.837 vs 0.492).
- The Turkish-specific encoder (BERTurk) beats the multilingual XLM-R base by about 1.8 points macro-F1 overall.
- Domain-adaptive pretraining (FinBERTurk) does not give a significant gain: +0.004 on KAP, −0.002 on news,
  all within one standard deviation over seeds.
- FinTurkBERT, pretrained on a larger Turkish financial corpus, is the best model on KAP (0.940) — a small,
  borderline-significant gain over BERTurk — and equal overall. Used off the shelf it reaches only 0.818
  (0.685 on KAP, where it calls 99 % of disclosures neutral): fine-tuning on our company-level labels adds
  +0.104 macro-F1 (p < 0.001).

### Significance ([`results/significance.md`](results/significance.md))

Paired bootstrap (10,000 resamples) and McNemar tests on the same test pairs (seed 42 models):

| Comparison (all test pairs) | Δ macro-F1 [95 % CI] | p (bootstrap) |
|---|---|---|
| BERTurk vs TF-IDF (KAP + news) | +0.050 [+0.040, +0.059] | < 0.001 |
| BERTurk vs XLM-R (KAP + news) | +0.019 [+0.011, +0.026] | < 0.001 |
| FinBERTurk vs BERTurk (KAP + news) | −0.004 [−0.009, +0.002] | 0.18 |
| FinTurkBERT vs BERTurk (KAP + news) | −0.002 [−0.007, +0.003]; on KAP +0.012 [+0.001, +0.023] | 0.45; KAP 0.046 |
| FinTurkBERT fine-tuned vs off-the-shelf | +0.104 [+0.092, +0.116] | < 0.001 |
| TF-IDF: KAP + news vs KAP only | +0.307 [+0.289, +0.325] | < 0.001 |
| XLM-R: KAP + news vs KAP only | +0.062 [+0.051, +0.073] | < 0.001 |

On the KAP test subset alone, adding news to training makes no significant difference for either model.

### Domain-adaptive pretraining: FinBERTurk

The closest existing model, FinTurkBERT (`ff112/FinTurkBERT`, an open-source project), adapts BERTurk to
Turkish financial text by domain-adaptive pretraining for sentence-level three-class sentiment. We instead
pretrain on our own corpus, restricted to the training period, and evaluate on company-level labels.
Following FinBERT, BERTurk was further pretrained with
masked language modeling on our own unlabeled financial corpus — KAP disclosures, finance-section news and
company news published **before the validation period** (108,876 documents, 47.1 M tokens) — for 6 h on a
Kaggle T4 (9,066 steps, 1.55 epochs, 128-token blocks, batch 64, lr 5e-5), then fine-tuned like BERTurk.
The MLM loss fell from 1.44 to 1.25 ([`results/finberturk_dapt_loss.png`](results/finberturk_dapt_loss.png)),
but classification accuracy stayed at the BERTurk level: BERTurk's general pretraining data already contains
news-like text and the task has ~12 k labeled examples, which leaves little for domain adaptation to add.

### Error analysis ([`results/error_analysis.md`](results/error_analysis.md))

BERTurk (KAP + news) errs on 7.1 % of test pairs (baseline 11.8 %). Among KAP disclosure types, financial
reports (numeric summaries) have the highest error rate. Many of the most confident "errors" are label or
matching noise rather than model mistakes: basketball results matched to sponsor companies (Türk Telekom,
Anadolu Efes), "Türkiye Sigorta Birliği" matched to Türkiye Sigorta, buyback notices labeled negative.
The model is well calibrated: above 0.95 confidence its error rate is 2.7 %.

### Explainability

- Baseline ([`results/explain_baseline.md`](results/explain_baseline.md)): the strongest word n-grams are
  meaningful ("zarardan kâra geçiş", "temettü", "yeni" vs "iptal", "kârdan zarara", "soruşturma", "tasfiye"),
  next to dataset-specific spurious cues ("2022", "chp", "suriye").
- BERTurk, Integrated Gradients on nine KAP test disclosures ([`results/attributions_berturk.png`](results/attributions_berturk.png),
  all nine in `results/attributions_berturk.html`): the model reads content ("negatiftir" in a rating outlook,
  "% -86" in a profit change, "vefatı") but leans heavily on the **company name** — a per-company prior
  learned from the label distribution. In the Karsan example the name and a +17 % revenue line outweigh the
  rest of a report the LLM labeled negative.

### Price validation ([`results/price_validation.md`](results/price_validation.md))

Event study against the BIST 100 (day 0 = first close after publication). For KAP, positive labels are
followed by a higher two-day abnormal return than negative ones (all splits: +0.34 vs −1.38 points,
t = 11.5; no difference on the day before), and the models' test predictions show the same split (BERTurk
+0.36 vs −0.97, FinBERTurk +0.35 vs −1.02, both t = 3.7). Prices: Yahoo Finance daily adjusted closes
(`scripts/fetch_prices.py`). For news the link is weak: there is already a difference on the day before publication
(stories that report a price move, coarse timestamps), and none on the 2026 test period.

## Data

We collected the data ourselves with our own scrapers: KAP notifications (disclosure pages, form fields and
attachments) and news from 6 national news sites (sitemaps), 8 Telegram channels and RSS feeds, about 95
Borsa Istanbul companies, 1 Jan 2023 – 1 Jul 2026 (the news archive starts in Oct 2023). The news was then
cleaned, deduplicated (exact and near-duplicate) and filtered for relevance (company matching, list-type items
with more than five companies dropped); KAP was filtered to the disclosure types that carry company news.
The data is **not** stored in this repository: news texts are copyrighted and the archives are large.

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
python scripts/fetch_prices.py --out data/prices
python scripts/price_validation.py --prices data/prices --data data/dataset --preds "results/preds_*.parquet"

# 6. Domain-adaptive pretraining (corpus built locally, training on Kaggle: kaggle/finberturk/)
python scripts/build_mlm_corpus.py --raw data/raw_news --kap labeling/input/kap_selected.jsonl \
  --items data/news/news_items.parquet --out data/mlm_corpus/corpus.txt
kaggle kernels push -p kaggle/finberturk        # private datasets: dlproject-data, dlproject-mlm-corpus
python scripts/plot_dapt_loss.py --info results/finberturk_dapt_info.json --out results/finberturk_dapt_loss.png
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
scripts/significance.py           paired bootstrap + McNemar tests between models
scripts/fetch_prices.py           daily prices (Yahoo Finance) for the 95 stocks and BIST 100
scripts/build_mlm_corpus.py       unlabeled pre-validation financial corpus for domain-adaptive pretraining
scripts/plot_dapt_loss.py         MLM loss curve figure
scripts/explain_baseline.py       most influential word n-grams of the baseline
scripts/render_attributions.py    Integrated-Gradients attributions -> HTML, figure, table
kaggle/finberturk/                Kaggle kernel: domain-adaptive pretraining + fine-tuning (FinBERTurk)
kaggle/finturkbert/               Kaggle kernel: FinTurkBERT off-the-shelf + fine-tuned
kaggle/explain/                   Kaggle kernel: fine-tune + save BERTurk, Integrated Gradients
kaggle/turkish-encoders/          Kaggle kernel for other Turkish encoders (prepared, not run)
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
