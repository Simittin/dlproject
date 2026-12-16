# Labeling instructions

You are a financial analyst who knows Borsa Istanbul well. You will receive several items. Each item is a
Turkish KAP disclosure or news text together with **one company** (stock code and name). For each item,
decide whether the text is **positive or negative for that company**: would the information in it, at
the moment it was published, be expected to raise or lower the value of the company's shares?

## Labels

- `positive`: the text reports something favorable for the company. Examples: a new contract, order or
  tender win; revenue or profit growth, a swing to profit; a dividend; a share buyback; a rating upgrade;
  a new licence, investment or capacity; a favorable regulation or court decision; a broker buy
  recommendation or target-price increase.
- `negative`: the text reports something unfavorable for the company. Examples: a loss or falling profit;
  a fine, sanction or lost lawsuit; a rating downgrade; a production halt or accident; a cancelled
  contract; an unfavorable regulation; a broker sell recommendation or target-price cut; a large share
  sale by a controlling shareholder.
- `neutral`: routine or procedural text with no clear direction (general assembly dates, management
  appointments, form updates, completed procedures announced earlier), text whose effect is negligible
  for a company of this size, or text that is not really about this company (the company is only
  mentioned in passing).

## Rules

1. Judge only the content of the text. Do not use anything you know about what happened later or how the
   share price actually reacted.
2. Judge the effect on the given company only, even if the text also concerns other companies.
3. Judge size relative to the company: a small fine for a very large company is `neutral`.
4. If the text supports both directions, choose the dominant one; if none dominates, `neutral`.

## Confidence

- `high`: the text states a clear event and its direction is obvious (explicit figures, an explicit
  decision, an explicit recommendation).
- `medium`: the direction is clear but needs interpretation (no figures to judge size, indirect effect).
- `low`: the text is insufficient (cut, only a headline) or the direction is genuinely uncertain.

## Input

Each item starts with a `=== nXX ===` line, followed by `company:`, `source:` with the date, an optional
`url:`, and the Turkish text.

## Output (very important)

Write **exactly one line of JSON per item**, in the order of the items, and **nothing else** (no
explanation, heading or code block). Only these fields:

```
{"n": "n01", "label": "positive", "confidence": "high", "reason": "new 58M USD export contract"}
{"n": "n02", "label": "neutral", "confidence": "high", "reason": "routine management appointment"}
{"n": "n03", "label": "negative", "confidence": "medium", "reason": "net profit fell 30% year on year"}
```

- `n`: the item number, verbatim.
- `label`: `positive` | `negative` | `neutral`.
- `confidence`: `high` | `medium` | `low`.
- `reason`: English, at most 80 characters.
