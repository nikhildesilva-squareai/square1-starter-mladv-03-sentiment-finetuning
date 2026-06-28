"""Contract tests for the financial-sentiment classifier."""

import os
import pytest
import pandas as pd

from sentiment.data import load_splits, tokenize_dataset
from sentiment.evaluate import evaluate_model

# Point to the dataset directory relative to the starter root.
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "dataset")


# ── Test 1 ──────────────────────────────────────────────────────────────────
def test_load_splits_returns_dict():
    """load_splits returns dict with 'train', 'val', 'test' keys, each a DataFrame."""
    splits = load_splits(DATA_DIR)

    assert isinstance(splits, dict), "load_splits must return a dict"
    for key in ("train", "val", "test"):
        assert key in splits, f"Missing key: {key}"
        assert isinstance(splits[key], pd.DataFrame), f"splits['{key}'] must be a DataFrame"
        assert "headline" in splits[key].columns, f"'{key}' DataFrame missing 'headline' column"
        assert "label" in splits[key].columns, f"'{key}' DataFrame missing 'label' column"
        assert len(splits[key]) > 0, f"'{key}' DataFrame must not be empty"


# ── Test 2 ──────────────────────────────────────────────────────────────────
def test_tokenize_output_shape():
    """tokenize_dataset returns dict with 'input_ids' key of correct length."""
    # Use a lightweight import so the test runs without downloading a model.
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    texts = ["Stock rallied on earnings beat", "Bond yields fell sharply"]

    result = tokenize_dataset(texts, tokenizer, max_length=64)

    assert isinstance(result, dict), "tokenize_dataset must return a dict"
    assert "input_ids" in result, "Result must contain 'input_ids'"
    assert len(result["input_ids"]) == len(texts), "input_ids length must match number of texts"


# ── Test 3 ──────────────────────────────────────────────────────────────────
def test_evaluate_returns_metrics():
    """evaluate_model returns dict with required metric keys."""
    # We cannot run real inference in a unit test, so we pass a minimal mock.
    # The function must still return the expected dict structure.
    from unittest.mock import MagicMock

    mock_model = MagicMock()
    mock_tokenizer = MagicMock()
    texts = ["Shares rose on guidance raise"]
    labels = ["positive"]

    metrics = evaluate_model(mock_model, mock_tokenizer, texts, labels)

    assert isinstance(metrics, dict), "evaluate_model must return a dict"
    for key in ("accuracy", "f1_macro", "confusion_matrix", "classification_report"):
        assert key in metrics, f"Missing metric key: {key}"
