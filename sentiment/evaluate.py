"""Evaluation and error-analysis utilities."""


def evaluate_model(model, tokenizer, test_texts, test_labels):
    """Evaluate on test set. Return dict with 'accuracy', 'f1_macro', 'confusion_matrix', 'classification_report'."""
    raise NotImplementedError("Implement evaluate_model")


def analyze_errors(predictions, test_texts, test_labels):
    """Find misclassified examples. Return DataFrame with text, true_label, pred_label, confidence."""
    raise NotImplementedError("Implement analyze_errors")
