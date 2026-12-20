# Baseline: most influential word n-grams

TF-IDF + logistic regression trained on kap + news (C = 4.0); positive coefficient = pushes towards *positive*. Company-name words excluded.

| # | towards positive | coef | towards negative | coef |
|---|---|---|---|---|
| 1 | yeni | +2.73 | iptal | -3.57 |
| 2 | zarardan kâra | +2.72 | zarara | -3.03 |
| 3 | tl zarardan | +2.72 | kârdan zarara | -2.91 |
| 4 | kâra geçiş | +2.72 | zarara geçiş | -2.91 |
| 5 | zarardan | +2.69 | tl kârdan | -2.91 |
| 6 | kâra | +2.36 | kârdan | -2.71 |
| 7 | en | +1.65 | zarar | -2.46 |
| 8 | pozitif | +1.64 | nedeniyle | -2.15 |
| 9 | temettü | +1.59 | negatif | -1.95 |
| 10 | küçüldü | +1.57 | chp | -1.74 |
| 11 | 2022 | +1.42 | 33 | -1.73 |
| 12 | 89 | +1.39 | neden | -1.71 |
| 13 | iyi | +1.37 | düşüş | -1.69 |
| 14 | milyar | +1.36 | olumsuz | -1.60 |
| 15 | güçlü | +1.31 | kaybetti | -1.59 |
| 16 | önemli | +1.29 | sendikası | -1.57 |
| 17 | yapılan açıklamaya | +1.28 | satış | -1.53 |
| 18 | kampanyası | +1.26 | soruşturma | -1.52 |
| 19 | ile | +1.24 | bazı | -1.50 |
| 20 | açıklamaya | +1.21 | altında | -1.49 |
| 21 | tarihleri | +1.21 | ya | -1.48 |
| 22 | doları | +1.18 | tasfiye | -1.48 |
| 23 | suriye | +1.17 | 2023 konsolide | -1.46 |
| 24 | 16 | +1.16 | satım | -1.45 |
| 25 | açıklamaya göre | +1.16 | kamu | -1.45 |
