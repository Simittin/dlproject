# DL Project Roadmap

**Topic:** Company-level positive/negative impact classification of Turkish KAP disclosures and news.
**Status as of:** 15 December 2026

---

## 1. What we have

| Data | Where | Size | Status |
|---|---|---|---|
| News archive (sitemaps of Sabah, Takvim, Cumhuriyet, Sözcü, Habertürk, Bloomberg HT; 8 Telegram channels; RSS) | `fintrex-data` release (private) | 1,456,670 records, 2023-10 → 2026-10 | Ready |
| Deduplication (strict-v4) | `news-deduplication`, `fintrex-data` release | 1,309,574 unique events (10.1% duplicates removed) | Ready |
| Relevance filter (95 stocks) | `pay1..4.zip` in release `data-llm-girdi-2026-12-11` | **248,811 candidate news items** (A = strong, B = weak candidates) | Ready, download pending (see Task 0) |
| LLM news labels (Claude Code, rules v5.1) | `FinTreX-SDP/llm-etiket`, `cikti/` | 4 shares × ~62k items (share 1 Yunus, 2 Egemen, **3 Melih**, 4 Batu) | **In progress** (batches rebuilt and rules v5/v5.1 on 15 Dec; nothing pushed yet on 16 Dec) |
| Human-reviewed evaluation set | `llm-etiket/girdi/eval` + `araclar/degerlendir.py` | 620 items | Ready (gold set) |
| KAP disclosures | `Desktop/kapdata/*.jsonl` | 50,520 disclosures, 2022-12 → 2026-10, 2.4 GB incl. attachment text | Raw |
| KAP labeling batches | `kap_labeling/input/KAP` | **14,239 disclosures, 364 batches** | **Ready to label** |
| KAP (disclosure, stock) table | `Desktop/econ/data/news/kap_news.parquet` | 54,823 rows | Ready (company mapping) |
| Daily prices (95 stocks + index) | `Desktop/econ/data/raw/*.IS.parquet` | 2023-01-02 → 2026-09-10 | Ready (optional validation) |

The proposal's "1.5–2 million raw items" holds (1.46M news + 50.5k KAP).

### FinTreX label schema → our binary task

A FinTreX label per item (same schema for news and KAP): `kapsam` (scope) ∈ {`hisse`, `sektor`, `makro`, `yok`}
= {stock, sector, macro, none}, a per-stock `yon` (direction) ∈ {-2..+2}, `guven` (confidence) ∈
{`yuksek`, `orta`, `dusuk`} = {high, medium, low}.

Our example is a **(text, company) pair**:

- `kapsam = hisse` and `yon > 0` → **positive**; `yon < 0` → **negative**
- `yon = 0`, `kapsam ∈ {yok, makro}` → excluded
- `guven = dusuk` → excluded (the proposal's "drop low-confidence labels")
- `kapsam = sektor` → excluded from the main experiment, optional extra experiment

The model input is conditioned on the company: `"{company name} [SEP] {text}"`. The same item can be
positive for one company and negative for another (e.g. oil price rise: TUPRS +, THYAO −).

---

## 2. Differences from the proposal

1. **KAP is not in the FinTreX queue.** We label it ourselves with the identical Turkish prompt
   (`KURALLAR.md`, kept in sync with llm-etiket; v5.1 as of 16 Dec), schema and model → `kap_labeling/`.
2. **Date range.** Proposal: 1 Jan 2023 – 1 Jul 2026. The news archive starts in 2023-10 and labels run to
   2026-10-15; KAP batches start 2023-01-01. The final paper should state the actual ranges.
3. **Schedule.** Labeling was due 27 Nov – 10 Dec; news labeling started 11 Dec. We close the gap by
   building the baseline on partial labels.

---

## 3. Tasks

### Task 0 — Access and environment (15–16 Dec)
- [x] GitHub CLI installed (`C:\Program Files\GitHub CLI\gh.exe`)
- [ ] `gh auth login` (interactive, must be run by us in a terminal; FinTreX-SDP membership needed)
- [ ] `gh release download data-llm-girdi-2026-12-11 -R FinTreX-SDP/fintrex-data -p "pay*.zip" -D data/pay`
- [ ] From Egemen: which share is labeled by whom, how far along, when `cikti/` will be pushed
- [ ] `aws login` (the CLI session has expired) — needed for training on AWS (Task 5)

**Check:** `pay1.zip` extracts and one batch's text and record ids can be read.

### Task 1 — Labels → training data converter (16–18 Dec)
- [ ] FinTreX `araclar/birlestir.py` → `etiketler.jsonl`; join with texts via `girdi/*/NNNNNN.json`
- [ ] `kap_labeling/tools/merge.py` → `labels.jsonl`; join with `kap_labeling/input/kap_selected.jsonl`
- [ ] One table (text, company, label, date, source, event_id) → `data/pairs.parquet`
- [ ] Distribution report: positive/negative ratio, per company, per source, confidence

**Check:** read 30 random pairs and confirm the labels make sense.

### Task 2 — KAP labeling (16–24 Dec, in parallel)
- [x] Filter: 26 news-carrying disclosure types from 2023-01-01 (circuit breakers, debt-instrument
  notices, forms, responsibility statements etc. dropped) → 14,239 disclosures
- [x] Text: title + summary + form fields (boilerplate removed), the attachment when the page says
  little; financial reports as a short income-statement summary (current vs same period last year)
- [x] Batches in the FinTreX format, runner and validator ported (`kap_labeling/`)
- [ ] Trial: `python kap_labeling/run.py input/KAP --max-batches 2`, then read the ~80 labels
- [ ] Main run: `python kap_labeling/run.py input/KAP --parallel 2` (364 batches, likely 1–2 days on a subscription)

**Check:** manually check 50 KAP labels; if agreement is below ~80%, fix the filter or the input text.

### Task 3 — Split (18–19 Dec)
- [ ] Chronological: train 2023-10 → 2025-09, val 2025-10 → 2026-03, test 2026-04 → 2026-10 (adjusted to label counts)
- [ ] **3-day gap** at the boundaries: dedup works within 72 hours, so copies of the same event must not straddle a boundary
- [ ] The same `event_id` stays in one split
- [ ] Class balancing in train only (undersampling or class weights); val/test keep the natural distribution

### Task 4 — Baseline (19–21 Dec)
- [ ] TF-IDF (word + character n-grams) + logistic regression, with a company token added to the input
- [ ] Metrics: accuracy, macro-F1, per-class P/R, confusion matrix

### Task 5 — Transformer on AWS (21–24 Dec)
- [ ] Main candidate: `dbmdz/bert-base-turkish-cased` (BERTurk); comparison: `xlm-roberta-base`
- [ ] max_len 256 (512 tried for KAP), fp16, batch 16, lr 2e-5, 3–4 epochs, early stopping on val macro-F1
- [ ] Compute: EC2 `g5.xlarge` (A10G 24 GB) or `g4dn.xlarge` (T4 16 GB) with the Deep Learning AMI, spot if available
  (G and VT instance quota is available on our AWS account).
  Fallback: local RTX 4050 6 GB (needs CUDA PyTorch; currently `torch 2.15.0+cpu`) or Kaggle.

### Work-in-progress presentation (last lecture)
Show: the data funnel (1.46M → 1.31M → 249k → N labeled pairs), label distribution, example labels,
baseline and the first BERTurk result.

### Task 6 — Evaluation and ablation (25 Dec – 10 Jan)
- [ ] Final training on all labels, mean over 3 seeds
- [ ] **Ablation:** (a) train on KAP only, (b) train on KAP + news; both evaluated on the same test sets (KAP-test and news-test reported separately)
- [ ] **Label quality:** agreement of the LLM labels on the 620-item human-reviewed set (`degerlendir.py`) + our model's score on the same set
- [ ] Error analysis: most confused item types, per-company performance, effect of text length
- [ ] (Optional) **Price validation:** label direction vs next-day abnormal return against the index. Prices end 2026-09-10 and need updating for October.

### Task 7 — Paper and code (until the final exam)
- [ ] IEEE template: data funnel, labeling protocol, split, result tables, ablation, limitations (an LLM label is not the actual price impact)
- [ ] Code: a reproducible pipeline with one command per step (`prepare → split → baseline → train → eval`)

---

## 4. Risks

| Risk | Mitigation |
|---|---|
| Labeling hits the subscription usage limit and slips | Build the pipeline on partial labels now; label set A (strong candidates) first |
| Positive/negative imbalance (positive news usually dominates) | macro-F1, class weights, balancing in train |
| Most (item, company) pairs come out as `direction = 0`, leaving little data | Add `sector` scope as extra data; relax the confidence threshold to `medium` |
| KAP texts are long and formulaic (legal text) | Only the explanation fields + title; boilerplate sentences removed |
| Noisy LLM labels | Measure on the 620-item gold set, drop `low` confidence, report it |

---

## 5. Open questions (for Egemen)

1. How far is each FinTreX share (owners are known: Yunus, Egemen, Melih, Batu), and when will `cikti/` be pushed?
2. Who runs the KAP labeling, with which Claude account?
3. Should `sector` scope be part of the main dataset?
4. Exact dates of the WIP presentation and the final submission?
