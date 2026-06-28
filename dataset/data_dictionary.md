# Data Dictionary — Financial Headline Sentiment

## Source

Synthetically generated from domain-specific financial-news templates.
Deterministic (seed 42); no external APIs used.

## Files

| File | Rows | Purpose |
|------|------|---------|
| `train.csv` | 1456 | Model training |
| `val.csv` | 312 | Hyper-parameter tuning / early stopping |
| `test.csv` | 313 | Final held-out evaluation |

**Total rows:** 2081

## Columns

| Column | Type | Description |
|--------|------|-------------|
| `headline` | string | A synthetic financial-news headline |
| `label` | string | Sentiment label: `positive`, `negative`, or `neutral` |

## Label Distribution (full dataset)

| Label | Count | Share |
|-------|-------|-------|
| `positive` | 721 | 34.6% |
| `negative` | 701 | 33.7% |
| `neutral` | 659 | 31.7% |

## Design Notes

- Headlines use domain-specific financial jargon (bearish, dovish, EPS beat, yield curve, etc.).
- The dataset deliberately includes *ambiguous* headlines where surface-level word sentiment
  disagrees with the market-level sentiment (e.g. "Fed cuts rates" uses the word *cut* but is
  positive for equities). These cases are the primary motivation for domain-adapted fine-tuning
  over a generic sentiment model.
- Company and entity names are fictional to avoid data-leakage from pre-training corpora.
