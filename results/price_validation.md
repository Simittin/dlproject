# Price validation (event study)

Abnormal return = stock - BIST 100, in percentage points; day 0 = first close after publication.
AR[-1] is the day before the item (should show no difference if there is no leakage).

| Labels | Subset | n (pos / neg) | AR[-1] pos / neg | CAR[0,1] pos / neg | diff | Welch t (p) | sign agreement | CAR[0,5] pos / neg |
|---|---|---|---|---|---|---|---|---|
| llm_labels_all_splits | all | 13263 / 6830 | 0.156 / -0.168 | 0.265 / -0.383 | 0.648 | 11.99 (3.8e-33) | 0.523 | 0.395 / -0.374 |
| llm_labels_all_splits | kap | 4726 / 1268 | 0.108 / -0.035 | 0.337 / -1.382 | 1.719 | 11.47 (1.8e-30) | 0.537 | 0.45 / -1.173 |
| llm_labels_all_splits | news | 8537 / 5562 | 0.182 / -0.198 | 0.225 / -0.155 | 0.38 | 6.91 (4.9e-12) | 0.517 | 0.364 / -0.191 |
| llm_labels_test | all | 2754 / 1674 | 0.014 / -0.261 | -0.006 / -0.253 | 0.247 | 2.27 (0.023) | 0.5 | -0.281 / -0.465 |
| llm_labels_test | kap | 650 / 227 | 0.043 / -0.356 | 0.418 / -1.111 | 1.529 | 4.33 (1.5e-05) | 0.537 | 0.548 / -1.005 |
| llm_labels_test | news | 2104 / 1447 | 0.006 / -0.246 | -0.137 / -0.119 | -0.018 | -0.16 (0.87) | 0.49 | -0.537 / -0.38 |
| model:transformer_bert-base-turkish-cased_kap+news_seed42 | all | 2793 / 1635 | -0.01 / -0.226 | -0.026 / -0.224 | 0.198 | 1.83 (0.068) | 0.497 | -0.316 / -0.409 |
| model:transformer_bert-base-turkish-cased_kap+news_seed42 | kap | 653 / 224 | 0.082 / -0.475 | 0.363 / -0.972 | 1.335 | 3.7 (0.00021) | 0.522 | 0.458 / -0.762 |
| model:transformer_bert-base-turkish-cased_kap+news_seed42 | news | 2140 / 1411 | -0.038 / -0.187 | -0.145 / -0.105 | -0.04 | -0.37 (0.71) | 0.49 | -0.552 / -0.353 |
| model:baseline_kap+news | all | 2732 / 1696 | -0.074 / -0.114 | 0.003 / -0.263 | 0.266 | 2.49 (0.013) | 0.512 | -0.224 / -0.554 |
| model:baseline_kap+news | kap | 694 / 183 | 0.057 / -0.507 | 0.327 / -1.133 | 1.46 | 3.86 (0.00012) | 0.523 | 0.425 / -0.912 |
| model:baseline_kap+news | news | 2038 / 1513 | -0.119 / -0.067 | -0.108 / -0.158 | 0.05 | 0.46 (0.64) | 0.509 | -0.445 / -0.511 |
| model:transformer_xlm-roberta-base_kap+news_seed42 | all | 2726 / 1702 | -0.047 / -0.158 | -0.005 / -0.249 | 0.244 | 2.27 (0.023) | 0.503 | -0.302 / -0.427 |
| model:transformer_xlm-roberta-base_kap+news_seed42 | kap | 658 / 219 | 0.092 / -0.519 | 0.365 / -1.007 | 1.372 | 3.72 (0.0002) | 0.519 | 0.439 / -0.732 |
| model:transformer_xlm-roberta-base_kap+news_seed42 | news | 2068 / 1483 | -0.092 / -0.104 | -0.123 / -0.138 | 0.015 | 0.13 (0.9) | 0.499 | -0.538 / -0.382 |
| model:transformer_xlm-roberta-base_kap_seed42 | all | 2858 / 1570 | -0.016 / -0.225 | -0.028 / -0.229 | 0.201 | 1.82 (0.069) | 0.5 | -0.243 / -0.546 |
| model:transformer_xlm-roberta-base_kap_seed42 | kap | 655 / 222 | 0.056 / -0.402 | 0.307 / -0.819 | 1.126 | 2.96 (0.0031) | 0.522 | 0.396 / -0.591 |
| model:transformer_xlm-roberta-base_kap_seed42 | news | 2203 / 1348 | -0.037 / -0.195 | -0.128 / -0.132 | 0.004 | 0.03 (0.97) | 0.495 | -0.433 / -0.539 |
| model:transformer_finberturk_kap+news_seed42 | all | 2808 / 1620 | -0.015 / -0.218 | -0.014 / -0.248 | 0.234 | 2.17 (0.03) | 0.498 | -0.311 / -0.418 |
| model:transformer_finberturk_kap+news_seed42 | kap | 667 / 210 | 0.069 / -0.471 | 0.35 / -1.02 | 1.37 | 3.7 (0.00022) | 0.522 | 0.45 / -0.82 |
| model:transformer_finberturk_kap+news_seed42 | news | 2141 / 1410 | -0.042 / -0.181 | -0.127 / -0.133 | 0.006 | 0.05 (0.96) | 0.492 | -0.548 / -0.359 |
