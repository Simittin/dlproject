# Test results

Macro-F1 and accuracy on the chronological test split (2026-01 – 2026-06); mean ± std over seeds.

| Model | Train data | Runs | KAP test (n=877) macro-F1 | acc | News test (n=3551) macro-F1 | acc | All (n=4428) macro-F1 | acc |
|---|---|---|---|---|---|---|---|---|
| TF-IDF + LogReg | KAP | 1 (seeds -) | 0.865 | 0.901 | 0.492 | 0.639 | 0.568 | 0.691 |
| TF-IDF + LogReg | KAP + news | 1 (seeds -) | 0.863 | 0.902 | 0.874 | 0.877 | 0.875 | 0.882 |
| BERTurk (dbmdz/bert-base-turkish-cased) | KAP | 3 (seeds 42, 43, 44) | 0.918 ± 0.006 | 0.937 ± 0.005 | 0.837 ± 0.009 | 0.847 ± 0.006 | 0.852 ± 0.007 | 0.865 ± 0.004 |
| BERTurk (dbmdz/bert-base-turkish-cased) | KAP + news | 3 (seeds 42, 43, 44) | 0.927 ± 0.006 | 0.945 ± 0.005 | 0.922 ± 0.000 | 0.925 ± 0.000 | 0.924 ± 0.001 | 0.929 ± 0.001 |
| XLM-R (FacebookAI/xlm-roberta-base) | KAP | 1 (seeds 42) | 0.903 | 0.926 | 0.830 | 0.838 | 0.844 | 0.855 |
| XLM-R (FacebookAI/xlm-roberta-base) | KAP + news | 1 (seeds 42) | 0.907 | 0.929 | 0.904 | 0.906 | 0.906 | 0.911 |
| FinBERTurk (ours: BERTurk + domain-adaptive pretraining) | KAP + news | 3 (seeds 42, 43, 44) | 0.931 ± 0.005 | 0.948 ± 0.003 | 0.920 ± 0.002 | 0.923 ± 0.002 | 0.923 ± 0.002 | 0.928 ± 0.002 |
| FinTurkBERT (ff112/FinTurkBERT, fine-tuned) | KAP + news | 3 (seeds 42, 43, 44) | 0.940 ± 0.004 | 0.955 ± 0.004 | 0.918 ± 0.002 | 0.921 ± 0.002 | 0.923 ± 0.001 | 0.928 ± 0.001 |
