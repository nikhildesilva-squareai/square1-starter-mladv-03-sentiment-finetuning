# Domain-Adapted Sentiment Classifier via Fine-Tuning — Square 1 AI starter

**Part of [Square 1 AI](https://square1-tutor.vercel.app) · Advanced Machine Learning · Project 3.**

✅ **Data included.** The dataset is committed in [`dataset/`](dataset/) — the same standardized, 100% synthetic, Square 1-owned dataset every learner uses (no third-party or personal data). You can also download it as a single zip from the project page on Square 1.

🚀 **Start here.** Implement the function stubs (they `raise NotImplementedError`) until the contract tests pass, then build out the full solution described in the project brief. Nova reviews your code + git history.

MIT licensed — fork it, build on it, put it in your portfolio.

---

# Domain-Adapted Sentiment Classifier via Fine-Tuning

## Scenario

A fintech analytics team needs a sentiment classifier that understands
financial language. Generic sentiment models struggle with domain jargon —
for example, "Fed cuts rates" contains the word *cut* but is **positive** for
equity markets. Your task is to fine-tune a transformer on labelled financial
headlines so the model learns these domain-specific sentiment cues.

## What You'll Build

1. **Data pipeline** — load and tokenize the provided financial-headline CSVs.
2. **Fine-tuned classifier** — adapt a pre-trained DistilBERT (or similar) for
   three-class sentiment classification (positive / negative / neutral).
3. **Evaluation suite** — measure accuracy, macro-F1, and confusion matrix on
   the held-out test set; perform error analysis to surface remaining failure
   modes.

## Deliverables

| Deliverable | File(s) |
|-------------|---------|
| Data loading & tokenization | `sentiment/data.py` |
| Model loading & training | `sentiment/model.py` |
| Evaluation & error analysis | `sentiment/evaluate.py` |
| End-to-end runner | `run.py` |
| Passing contract tests | `tests/test_sentiment.py` |

## Quick Start

```bash
pip install -r requirements.txt
python run.py
```

## Dataset

Place the `dataset/` folder (containing `train.csv`, `val.csv`, `test.csv`)
alongside this starter. Each CSV has two columns: `headline` and `label`.
