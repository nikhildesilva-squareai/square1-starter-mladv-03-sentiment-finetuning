"""Data loading and tokenization utilities."""


def load_splits(data_dir):
    """Load train/val/test CSVs from data_dir. Return dict of DataFrames."""
    raise NotImplementedError("Implement load_splits")


def tokenize_dataset(texts, tokenizer, max_length=128):
    """Tokenize a list of texts using a HuggingFace tokenizer. Return dict of tensors."""
    raise NotImplementedError("Implement tokenize_dataset")
