"""Model loading and training utilities."""


def load_base_model(model_name="distilbert-base-uncased", num_labels=3):
    """Load a pre-trained model + tokenizer for sequence classification."""
    raise NotImplementedError("Implement load_base_model")


def train_model(model, train_data, val_data, epochs=3, lr=2e-5):
    """Fine-tune the model. Return training history (list of dicts with loss, val_accuracy)."""
    raise NotImplementedError("Implement train_model")
