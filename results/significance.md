# Significance tests

Test split, n = 4428; 10000 paired bootstrap resamples; 95 % intervals.

## Models: macro-F1 [95 % CI]

| Model | KAP | News | All |
|---|---|---|---|
| TF-IDF (KAP+news) | 0.863 [0.835, 0.889] | 0.874 [0.863, 0.885] | 0.875 [0.865, 0.885] |
| TF-IDF (KAP) | 0.865 [0.837, 0.891] | 0.492 [0.476, 0.508] | 0.568 [0.552, 0.583] |
| BERTurk (KAP+news) | 0.927 [0.907, 0.946] | 0.923 [0.913, 0.931] | 0.924 [0.916, 0.932] |
| FinBERTurk (KAP+news) | 0.928 [0.908, 0.948] | 0.918 [0.908, 0.927] | 0.921 [0.912, 0.929] |
| FinTurkBERT (KAP+news) | 0.939 [0.919, 0.956] | 0.918 [0.908, 0.927] | 0.922 [0.914, 0.930] |
| FinTurkBERT (off-the-shelf) | 0.685 [0.644, 0.723] | 0.835 [0.822, 0.847] | 0.818 [0.806, 0.831] |
| XLM-R (KAP+news) | 0.907 [0.884, 0.928] | 0.904 [0.893, 0.913] | 0.906 [0.897, 0.914] |
| XLM-R (KAP) | 0.903 [0.879, 0.924] | 0.830 [0.817, 0.842] | 0.844 [0.833, 0.855] |

## Pairwise: difference in macro-F1 (A − B) [95 % CI], bootstrap p, McNemar p

| A vs B | Subset | Δ macro-F1 [95 % CI] | p (bootstrap) | Δ accuracy [95 % CI] | McNemar (A✓B✗ / A✗B✓) | p (McNemar) |
|---|---|---|---|---|---|---|
| BERTurk (KAP+news) vs TF-IDF (KAP+news) | kap | +0.064 [+0.039, +0.090] | < 0.001 | +0.042 [+0.024, +0.062] | 54 / 17 | < 0.001 |
| BERTurk (KAP+news) vs TF-IDF (KAP+news) | news | +0.049 [+0.038, +0.060] | < 0.001 | +0.048 [+0.038, +0.059] | 275 / 103 | < 0.001 |
| BERTurk (KAP+news) vs TF-IDF (KAP+news) | all | +0.050 [+0.040, +0.059] | < 0.001 | +0.047 [+0.038, +0.057] | 329 / 120 | < 0.001 |
| FinBERTurk (KAP+news) vs BERTurk (KAP+news) | kap | +0.002 [-0.012, +0.015] | 0.834 | +0.002 [-0.008, +0.013] | 12 / 10 | 0.832 |
| FinBERTurk (KAP+news) vs BERTurk (KAP+news) | news | -0.005 [-0.011, +0.001] | 0.105 | -0.005 [-0.011, +0.001] | 47 / 64 | 0.129 |
| FinBERTurk (KAP+news) vs BERTurk (KAP+news) | all | -0.004 [-0.009, +0.002] | 0.183 | -0.003 [-0.009, +0.002] | 59 / 74 | 0.225 |
| FinTurkBERT (KAP+news) vs BERTurk (KAP+news) | kap | +0.012 [+0.001, +0.023] | 0.046 | +0.009 [+0.001, +0.018] | 12 / 4 | 0.077 |
| FinTurkBERT (KAP+news) vs BERTurk (KAP+news) | news | -0.005 [-0.011, +0.001] | 0.143 | -0.004 [-0.011, +0.001] | 52 / 68 | 0.171 |
| FinTurkBERT (KAP+news) vs BERTurk (KAP+news) | all | -0.002 [-0.007, +0.003] | 0.451 | -0.002 [-0.007, +0.003] | 64 / 72 | 0.548 |
| FinTurkBERT (KAP+news) vs FinBERTurk (KAP+news) | kap | +0.010 [-0.004, +0.025] | 0.147 | +0.007 [-0.003, +0.017] | 14 / 8 | 0.286 |
| FinTurkBERT (KAP+news) vs FinBERTurk (KAP+news) | news | +0.000 [-0.006, +0.007] | 0.972 | +0.000 [-0.006, +0.006] | 65 / 64 | 1.000 |
| FinTurkBERT (KAP+news) vs FinBERTurk (KAP+news) | all | +0.002 [-0.004, +0.007] | 0.597 | +0.002 [-0.004, +0.007] | 79 / 72 | 0.625 |
| FinTurkBERT (KAP+news) vs FinTurkBERT (off-the-shelf) | kap | +0.254 [+0.214, +0.296] | < 0.001 | +0.139 [+0.113, +0.165] | 140 / 18 | < 0.001 |
| FinTurkBERT (KAP+news) vs FinTurkBERT (off-the-shelf) | news | +0.083 [+0.071, +0.096] | < 0.001 | +0.073 [+0.062, +0.085] | 349 / 89 | < 0.001 |
| FinTurkBERT (KAP+news) vs FinTurkBERT (off-the-shelf) | all | +0.104 [+0.092, +0.116] | < 0.001 | +0.086 [+0.076, +0.097] | 489 / 107 | < 0.001 |
| BERTurk (KAP+news) vs XLM-R (KAP+news) | kap | +0.020 [+0.001, +0.040] | 0.046 | +0.015 [+0.000, +0.030] | 28 / 15 | 0.066 |
| BERTurk (KAP+news) vs XLM-R (KAP+news) | news | +0.019 [+0.011, +0.028] | < 0.001 | +0.019 [+0.011, +0.027] | 145 / 77 | < 0.001 |
| BERTurk (KAP+news) vs XLM-R (KAP+news) | all | +0.019 [+0.011, +0.026] | < 0.001 | +0.018 [+0.011, +0.025] | 173 / 92 | < 0.001 |
| TF-IDF (KAP+news) vs TF-IDF (KAP) | kap | -0.002 [-0.018, +0.014] | 0.826 | +0.001 [-0.010, +0.013] | 15 / 14 | 1.000 |
| TF-IDF (KAP+news) vs TF-IDF (KAP) | news | +0.382 [+0.363, +0.401] | < 0.001 | +0.238 [+0.220, +0.257] | 1083 / 237 | < 0.001 |
| TF-IDF (KAP+news) vs TF-IDF (KAP) | all | +0.307 [+0.289, +0.325] | < 0.001 | +0.191 [+0.176, +0.206] | 1098 / 251 | < 0.001 |
| XLM-R (KAP+news) vs XLM-R (KAP) | kap | +0.004 [-0.017, +0.025] | 0.704 | +0.003 [-0.013, +0.019] | 27 / 24 | 0.780 |
| XLM-R (KAP+news) vs XLM-R (KAP) | news | +0.074 [+0.062, +0.086] | < 0.001 | +0.069 [+0.057, +0.081] | 358 / 113 | < 0.001 |
| XLM-R (KAP+news) vs XLM-R (KAP) | all | +0.062 [+0.051, +0.073] | < 0.001 | +0.056 [+0.046, +0.066] | 385 / 137 | < 0.001 |
