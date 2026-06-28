#!/usr/bin/env python3
"""End-to-end runner for the financial-sentiment fine-tuning project."""

from sentiment import (
    load_splits,
    tokenize_dataset,
    load_base_model,
    train_model,
    evaluate_model,
    analyze_errors,
)

DATA_DIR = "dataset"
MODEL_NAME = "distilbert-base-uncased"
NUM_LABELS = 3
EPOCHS = 3
LR = 2e-5
MAX_LENGTH = 128


def main():
    # 1. Load data
    print("Loading data …")
    splits = load_splits(DATA_DIR)
    train_df = splits["train"]
    val_df = splits["val"]
    test_df = splits["test"]
    print(f"  train={len(train_df)}  val={len(val_df)}  test={len(test_df)}")

    # 2. Load base model + tokenizer
    print(f"Loading base model: {MODEL_NAME} …")
    model, tokenizer = load_base_model(MODEL_NAME, num_labels=NUM_LABELS)

    # 3. Tokenize
    print("Tokenizing …")
    train_enc = tokenize_dataset(train_df["headline"].tolist(), tokenizer, max_length=MAX_LENGTH)
    val_enc = tokenize_dataset(val_df["headline"].tolist(), tokenizer, max_length=MAX_LENGTH)
    test_enc = tokenize_dataset(test_df["headline"].tolist(), tokenizer, max_length=MAX_LENGTH)

    # 4. Train
    print(f"Training for {EPOCHS} epochs …")
    history = train_model(model, (train_enc, train_df["label"]), (val_enc, val_df["label"]), epochs=EPOCHS, lr=LR)
    for epoch_info in history:
        print(f"  epoch {epoch_info.get('epoch', '?')}: loss={epoch_info.get('loss', '?'):.4f}  val_acc={epoch_info.get('val_accuracy', '?'):.4f}")

    # 5. Evaluate
    print("Evaluating on test set …")
    metrics = evaluate_model(model, tokenizer, test_df["headline"].tolist(), test_df["label"].tolist())
    print(f"  Accuracy:   {metrics['accuracy']:.4f}")
    print(f"  Macro-F1:   {metrics['f1_macro']:.4f}")
    print(f"\nClassification Report:\n{metrics['classification_report']}")

    # 6. Error analysis
    print("Running error analysis …")
    errors_df = analyze_errors(metrics.get("predictions", []), test_df["headline"].tolist(), test_df["label"].tolist())
    print(f"  {len(errors_df)} misclassified examples")
    if len(errors_df) > 0:
        print(errors_df.head(10).to_string(index=False))

    print("\nDone.")


if __name__ == "__main__":
    main()
