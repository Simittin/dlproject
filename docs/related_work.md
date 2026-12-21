# Related work notes (for the paper)

Checked on 20 Dec 2026. "Verified" = page or repository opened; bibliographic details must still be
double-checked when the BibTeX file is written.

## Closest works and how ours differs

| Work | What it does | Difference from ours |
|---|---|---|
| Yıldız & Kaya, "Does Macro News Outweigh Firm News? LLM-Enriched Evidence on Weekly Return Predictability from Borsa İstanbul", *Int. J. Financial Studies* 14(12):331, 2026, doi:10.3390/ijfs14120331 (verified) | 59,103 Turkish news texts (GDELT, bank bulletins, CBRT releases) on 8 BIST stocks, 2018–2025; sentiment/relevance from an ensemble of 3 LLMs (GPT-4.1 Nano, Llama 3.3 70B, Gemma 4 26B), Krippendorff's α ≈ 0.69; no human validation; embeddings (incl. FinTurkBERT) + classical classifiers predict **weekly return direction** (accuracy 53.8 %) | They predict returns from aggregated news; we classify the **impact of each item on the company it concerns**, include **KAP disclosures**, cover **95 companies**, fine-tune encoders on the LLM labels, and validate labels with an event study instead of using them as features |
| FinTurkBERT, Akyol, Topal, Göksu (GitHub furkngoksu/FinTurkBERT, HF `ff112/FinTurkBERT`, 2026; open-source project, no paper) (verified) | BERTurk + domain-adaptive pretraining on Turkish financial text + LoRA; sentence-level 3-class sentiment; reports 84.4 % acc vs BERTurk 81.8 % on their held-out set | Sentence-level, not company-conditioned; no KAP-specific dataset; we build our own DAPT corpus restricted to the training period and find no significant gain on our task |
| Sinha et al., "SEntFiN 1.0: Entity-aware sentiment analysis for financial news", *JASIST* 73(9):1314–1335, 2022 (verified) | 10,753 English headlines, human-annotated sentiment per entity; RoBERTa/FinBERT F1 ≈ 0.93 | English, human labels, headlines only; ours is Turkish, LLM-labeled at scale, full texts and regulatory disclosures |
| Tang et al., "FinEntity: Entity-level sentiment classification for financial texts", EMNLP 2023, arXiv:2310.12406 (found) | Entity spans + entity-level sentiment in English financial news | English; no disclosures; human annotation |
| Araci, "FinBERT", arXiv:1908.10063, 2019 (in proposal) | Further-pretrained BERT for English financial sentiment | English, sentence-level |
| Lopez-Lira & Tang, "Can ChatGPT forecast stock price movements?", arXiv:2304.07619 (in proposal) | LLM scores English headlines, relates scores to next-day returns | We use the LLM as an annotator and train a small encoder; Turkish |
| Deng et al., arXiv:2212.11311, 2022 (found; title to confirm) | LLM (chain-of-thought) labels financial social-media posts, distilled into a smaller model | Same "LLM labels → small model" idea; we add two-LLM agreement and price validation, Turkish news + KAP |
| Sivri, "Combining sentiment analysis models using stacking ensemble learning techniques on BIST30 stocks", HENDESE 1(2):91–97, 2024 (found) | Stacking ensemble (LSTM, BERT, NB, SVM) for sentiment of news on BIST30 stocks | Small classical setup; not company-conditioned; no disclosures |
| Kilimci, "Financial sentiment analysis with deep ensemble models", 2020 (found; venue to confirm) | Deep ensembles on Turkish and English financial tweets (acc ≈ 78 %) | Tweets; not company-level |

## Method / background references

- Schweter, BERTurk (Zenodo, 2020) — base encoder.
- Conneau et al., XLM-R, ACL 2020 — multilingual comparison.
- Gururangan et al., "Don't Stop Pretraining", ACL 2020 — domain-adaptive pretraining.
- Sundararajan et al., Integrated Gradients, ICML 2017 — attributions.
- MacKinlay, "Event studies in economics and finance", J. Econ. Lit. 1997 — price validation.
- Gilardi et al., "ChatGPT outperforms crowd workers for text-annotation tasks", PNAS 2023 — LLM annotation.
- Malo et al., Financial PhraseBank, JASIST 2014 — classic financial sentiment benchmark.
- Qwen2.5 technical report (2024); vLLM (Kwon et al., SOSP 2023) — labeling stack.

## One-sentence novelty (quick test of the hand-out)

Unlike SEntFiN/FinEntity (English, human-labeled) and the Turkish works above (sentence- or stock-level
sentiment, return prediction), we build the first Turkish dataset that labels **each KAP disclosure and news
item for the specific BIST company it concerns**, at scale with LLMs whose labels we check against each other
and against abnormal stock returns, and compare fine-tuned Turkish encoders on it.
