# Roadmap

Follows the proposal (`Dl_Proposal (1).pdf`) section by section. Status as of 21 December 2026;
deadline **Thursday 24 December 2026**.

## Proposal in one paragraph

Build a dataset of Turkish KAP notifications and news (1 Jan 2023 – 1 Jul 2026), label it as **positive or
negative for the related company** with a large language model, and compare a **TF-IDF + logistic regression**
baseline with a **fine-tuned pre-trained Turkish transformer encoder**, using a **chronological
train/validation/test split**. Metrics: **accuracy and macro F1**. Ablation: **KAP only vs KAP + news**.
Fallbacks: class weighting; remove duplicates and irrelevant news, manually check a random sample of labels,
drop low-confidence labels.

## Decisions made while implementing

| Topic | Decision |
|---|---|
| Companies | The 95 Borsa Istanbul companies whose KAP disclosures were collected |
| Unit | One (item, company) pair. KAP: the filer or a related tracked stock. News: each tracked company named in the text |
| LLM output | `positive` / `negative` / `neutral` + confidence (`labeling/PROMPT.md`) |
| Labeling model | Qwen2.5-14B-Instruct-AWQ on AWS (vLLM) for the whole dataset; Claude Sonnet 5.5 on the first 5,080 KAP pairs as a reference (the subscription quota did not allow more) |
| Training labels | Binary: neutral, low-confidence and invalid outputs dropped |
| News selection | Items naming more than 5 tracked companies (price lists, market summaries) skipped |
| Repeats | Daily share-buyback notices kept once per company per month |
| Split | train < 2025-07-01 ≤ val < 2026-01-01 ≤ test < 2026-07-01, 3-day gaps before boundaries |

Legend: ✅ done · ⏳ to do

## 1. Data
- ✅ KAP: 26 news-carrying disclosure types, text cleaned, financial reports summarised → 13,519 pairs
- ✅ News: raw archive (1,457,094 items) downloaded and verified; period filter and cleaning
- ✅ Company matching (aliases + ticker codes, ambiguous codes excluded) → 41,293 items
- ✅ Deduplication (exact + near-duplicate within 72 h per company) → 39,932 items
- ✅ Labeling: KAP 13,519 + news 51,807 pairs with Qwen2.5-14B
- ✅ LLM agreement check: Qwen vs Claude on 5,080 KAP pairs (direction agreement 96.4 %)
- ✅ Dataset: train 11,981 / val 3,967 / test 4,428
- ⏳ **Manual check** of a random sample of labels — skipped for now (decision 18 Dec); the two-LLM agreement and the error analysis cover label quality in part

## 2. Method
- ✅ Baseline: TF-IDF (word + char n-grams) + logistic regression, class-weighted, C chosen on validation
- ✅ Proposed: BERTurk (`dbmdz/bert-base-turkish-cased`) fine-tuned, input (company name, text), class-weighted
  loss, max length 256, 4 epochs, best validation epoch kept; 3 seeds

## 3. Evaluation
- ✅ Accuracy and macro F1 on the test split, per family (`results/summary.md`)
- ✅ Baseline vs proposed
- ✅ Ablation: KAP only vs KAP + news
- ✅ Error analysis (`results/error_analysis.md`): financial reports hardest for KAP; many confident errors are label/matching noise (sports teams, name clashes)
- ✅ Second encoder: XLM-R base (1 seed) — 0.906 vs BERTurk 0.924 macro-F1 overall
- ✅ Price validation (`results/price_validation.md`): KAP labels and predictions line up with 2-day abnormal returns; news do not
- ✅ Domain-adaptive pretraining (FinBERTurk, Kaggle): BERTurk + 6 h MLM on our pre-validation financial corpus (47 M tokens); 0.923 ± 0.002 overall vs BERTurk 0.924 ± 0.001 — no significant gain
- ✅ FinTurkBERT (existing Turkish financial DAPT model): fine-tuned 0.923 overall, best on KAP (0.940); off-the-shelf 0.818 — fine-tuning on our labels adds +0.104 (p < 0.001)
- ✅ Significance tests (`results/significance.md`): paired bootstrap + McNemar for all main comparisons
- ✅ Explainability: baseline n-grams (`results/explain_baseline.md`); BERTurk Integrated Gradients (`results/attributions_berturk.*`) — content cues plus a strong company-name prior
- ✅ Related work notes (`docs/related_work.md`)

## 4. Timeline (proposal Section VI)

| Dates | Task | Owner | Status |
|---|---|---|---|
| Nov 13 – Nov 26 | Data cleaning and deduplication | Egemen | ✅ (late) |
| Nov 27 – Dec 10 | Labeling with an LLM | Egemen | ✅ (late) |
| Dec 11 – Dec 24 | Baseline and deep learning model | Ahmet Melih | ✅ |
| Last lecture | Work-in-progress presentation | Both | ⏳ |
| Dec 25 – Jan 10 | Evaluation and ablation | Ahmet Melih | ✅ (incl. error analysis, price validation, XLM-R) |
| Until 24 Dec | Final paper and code | Both | ⏳ |

## 5. Risks (proposal Section VII) — outcome

| Risk | What happened |
|---|---|
| Insufficient labeled data | 20,453 binary pairs after filtering; enough for stable results (seed std ≤ 0.009) |
| Low label quality | Two-LLM agreement measured; neutral/low-confidence dropped; error analysis shows remaining noise (sports-team names, name clashes) |
| Class imbalance | KAP 80 % positive; class weights in both models; macro F1 reported |
| Labeling cost / quota | Claude quota ran out after 5,080 pairs; switched to an open model on AWS (~17 $ in credits); FinBERTurk trained on Kaggle's free GPU |

## 6. Infrastructure (to clean up by 24 Dec)
- AWS eu-central-1: instance `dlproject-gpu` (g6.xlarge, **stopped**), its 150 GB disk, key pair, security group.
  Terminate after the final results are archived (disk costs ~0.5 $/day while it exists).
