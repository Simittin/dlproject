# KAP labeling

Labels KAP disclosures with Claude Code under exactly the same prompt, schema and model as the FinTreX
news labels, so that the "KAP only vs KAP + news" ablation compares labels produced the same way.

Ported from [FinTreX-SDP/llm-etiket](https://github.com/FinTreX-SDP/llm-etiket) (commit in
`SOURCE_llm-etiket_commit.txt`). Code identifiers and docs are English; everything the model sees is the
FinTreX original: `KURALLAR.md` unchanged (v5.1, rules version `58d37ef8`; keep it in sync with
llm-etiket whenever FinTreX updates it), the Turkish task line, retry message
and validation messages, and the Turkish batch format (`kaynak: ... | tarih: ... UTC`).

## Steps

```
python scripts/prepare_kap.py --kap C:/Users/Melih/Desktop/kapdata --out kap_labeling/input/KAP   # done: 14,239 disclosures, 364 batches
python kap_labeling/run.py input/KAP --max-batches 2      # trial (~80 disclosures); the v4-rules trial is in archive/v4_trial
python kap_labeling/run.py input/KAP --parallel 2         # main run; resumable, STOP file to stop
python kap_labeling/tools/status.py                       # progress
python kap_labeling/tools/merge.py                        # -> kap_labeling/labels.jsonl
```

Uses the Claude subscription of whoever runs it (`claude -p`, model `claude-sonnet-5-5`); it shares the
usage limit with any FinTreX share being labeled on the same account.

## Label schema (same as FinTreX)

| Field | Values | Meaning |
|---|---|---|
| `kapsam` | `hisse` / `sektor` / `makro` / `yok` | scope: stock / sector / macro / none |
| `yon` | `{"CODE": -2..2}`, `{"TUMU": v}` for macro | direction per stock |
| `guven` | `yuksek` / `orta` / `dusuk` | confidence: high / medium / low |
| `not` | short Turkish reason | note |

`tools/merge.py` writes the same keys as FinTreX `etiketler.jsonl`, so the two files concatenate directly.

## Which disclosures

26 disclosure types that carry company news (`KEEP` in `scripts/prepare_kap.py`), from 2023-01-01.
Dropped as routine: circuit-breaker notices, debt-instrument and warrant notices, company forms,
responsibility statements, activity/governance/sustainability reports, general-assembly and
articles-of-association notices. Financial reports are given as a short income-statement summary
(current period vs the same period last year).
