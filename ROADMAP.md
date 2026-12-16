# Roadmap

Follows the proposal (`Dl_Proposal (1).pdf`) section by section. Status as of 16 December 2026.

## Proposal in one paragraph

Build a dataset of Turkish KAP notifications and news (1 Jan 2023 – 1 Jul 2026, ~1.5–2M raw items before
deduplication), label a class-balanced subset as **positive or negative for the related company** with a
large language model, and compare a **TF-IDF + logistic regression** baseline with a **fine-tuned
pre-trained Turkish transformer encoder**, using a **chronological train/validation/test split**.
Metrics: **accuracy and macro F1**. Ablation: **KAP only vs KAP + news**. Fallbacks: label more items and
use class weighting; remove duplicates and irrelevant news, manually check a random sample of labels,
drop low-confidence labels.

## Decisions made while implementing

| Topic | Decision |
|---|---|
| Companies | The 95 Borsa Istanbul companies whose KAP disclosures were collected (`labeling/tools/common.py`) |
| Unit | One (item, company) pair. KAP: the filer, or a related stock among the 95. News: each of the 95 named in the text (matched by program) |
| LLM output | `positive` / `negative` / `neutral` + confidence `high` / `medium` / `low` (`labeling/PROMPT.md`, Claude via Claude Code, one model for all) |
| Training labels | Binary: neutral and low-confidence pairs are dropped (proposal: drop irrelevant and low-confidence labels) |
| News data | Our own raw news archive, our own cleaning and deduplication |

## 1. Data

### 1a. KAP (done → labeling)
- [x] 26 disclosure types that carry company news kept; routine ones dropped (circuit breakers,
  debt-instrument and warrant notices, forms, responsibility statements, governance/sustainability reports...)
- [x] Text: title, summary and form fields with boilerplate removed; the attachment when the page says
  little; financial reports as a short income-statement summary (current vs same period last year)
- [x] Period 2023-01-01 – 2026-07-01 → **13,206 disclosures, 13,519 (disclosure, company) pairs, 347 batches**
- [x] Trial (2 batches): labels checked by reading all 80 — sensible
- [ ] **Labeling running** (`labeling/run.py input/KAP --parallel 2`)

### 1b. News (in progress)
- [ ] Download the raw archive (news sites + Telegram + RSS) to `data/raw_news/` and verify checksums
- [ ] Cleaning: keep 2023-01-01 – 2026-07-01, drop empty/very short texts and page boilerplate
- [ ] Company matching: names/aliases of the 95 companies in the text → (news, company) pairs; skip
  passing mentions where possible (e.g. a company name inside a list of many)
- [ ] Deduplication: exact (normalised text hash) + near-duplicate (shingle similarity within a time window),
  keep the earliest item of each group
- [ ] Measure the funnel: raw → in period → with a company → after dedup
- [ ] Choose the labeled subset size from the measured labeling cost (KAP: ~40 pairs per ~17 s batch on a
  Claude subscription, usage limits permitting)
- [ ] Label the news subset with the same prompt and model

### 1c. Dataset
- [ ] Join labels with texts → `data/pairs.parquet` (text, company, label, date, source, family = kap/news)
- [ ] Drop neutral and low-confidence pairs
- [ ] Remove remaining duplicates, including templated repeats (daily share-buyback notices are nearly
  identical text with the same label: keep a limited number per company)
- [ ] **Manual check** of a random sample of labels (e.g. 100 pairs, both of us), report agreement
- [ ] **Chronological split**, e.g. train 2023-01 – 2025-06, val 2025-07 – 2025-12, test 2026-01 – 2026-06,
  with a few days' gap at the boundaries so copies of one story do not straddle them
- [ ] Class balance: balanced subset for training (and class weights), val/test in natural distribution

## 2. Method
- [ ] **Baseline:** TF-IDF (word + character n-grams) + logistic regression; the company name is part of the input
- [ ] **Proposed:** pre-trained Turkish transformer encoder (`dbmdz/bert-base-turkish-cased`, BERTurk) fine-tuned
  for binary classification; input `"{company name} [SEP] {text}"`, max length 256–512
- [ ] Compute: AWS EC2 `g5.xlarge` (A10G 24 GB), Deep Learning AMI; G/VT quota available; `aws login` needed

## 3. Evaluation
- [ ] Accuracy and macro F1 (+ per-class precision/recall, confusion matrix) on the test split
- [ ] Baseline vs proposed
- [ ] **Ablation:** train on KAP only vs KAP + news, evaluated on the same test sets (KAP-test and news-test reported separately)
- [ ] Error analysis: confused item types, per-company results

## 4. Timeline (proposal Section VI, adjusted)

| Dates | Task | Owner |
|---|---|---|
| Nov 13 – Nov 26 | Data cleaning and deduplication | Egemen |
| Nov 27 – Dec 10 | Labeling with an LLM | Egemen |
| Dec 11 – Dec 24 | Baseline and deep learning model | Ahmet Melih |
| Last lecture | Work-in-progress presentation | Both |
| Dec 25 – Jan 10 | Evaluation and ablation | Ahmet Melih |
| Until final exam | Final paper and code | Both |

Status 16 Dec: KAP prepared and being labeled; news cleaning/dedup and labeling still to do (behind schedule),
so the baseline and transformer are built first on KAP labels and re-run when news labels arrive.

## 5. Risks (proposal Section VII)

| Risk | Fallback |
|---|---|
| Insufficient labeled data (underfitting) | Label more items from the unlabeled archive; class weighting |
| Low data or label quality | Remove duplicates and irrelevant news; manual check of a random label sample; drop low-confidence labels |
| Strong class imbalance (KAP trial: 44 positive vs 3 negative of 80) | Macro F1, class weights, balanced training subset; label more news (more negative events) |
| Labeling slowed by subscription usage limits | Runner waits and resumes automatically; label KAP first |
