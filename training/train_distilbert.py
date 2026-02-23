"""
Fine-tune DistilBERT for Intent Classification.
Fine-tunes a pre-trained DistilBERT model on telecom intent data.
Saves model and tokenizer for production use.

Requires: transformers>=2.11.0, torch>=1.5.0
"""

import json
import os
import numpy as np

# Check for dependencies before proceeding
try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    from transformers import (
        DistilBertForSequenceClassification,
        DistilBertTokenizer,
        AdamW,
        get_linear_schedule_with_warmup,
    )
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


class IntentDataset(Dataset):
    """PyTorch dataset for intent classification."""

    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def load_data(filepath):
    """Load JSONL training data."""
    texts, labels = [], []
    with open(filepath, "r") as f:
        for line in f:
            example = json.loads(line.strip())
            texts.append(example["text"])
            labels.append(example["intent"])
    return texts, labels


def train_distilbert(
    train_path="data/train.jsonl",
    test_path="data/test.jsonl",
    output_dir="models/saved/distilbert_intent_classifier",
    max_length=128,
    epochs=5,
    batch_size=16,
    learning_rate=2e-5,
):
    """
    Fine-tune DistilBERT for intent classification.

    Architecture:
        DistilBERT(base-uncased) → Linear(768, num_intents) → Softmax
    """
    if not HAS_TRANSFORMERS:
        print("=" * 60)
        print("PyTorch and/or Transformers are not installed.")
        print("To train DistilBERT, install:")
        print("  pip install torch==1.5.1 transformers==2.11.0")
        print("")
        print("The service works without training using mock predictions.")
        print("This script is for when you want to train a real model.")
        print("=" * 60)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load data
    print("Loading training data...")
    train_texts, train_labels = load_data(train_path)
    test_texts, test_labels = load_data(test_path)
    print(f"  Train: {len(train_texts)} examples")
    print(f"  Test:  {len(test_texts)} examples")

    # Encode labels
    unique_labels = sorted(set(train_labels))
    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
    num_intents = len(unique_labels)

    train_label_ids = [label_to_idx[l] for l in train_labels]
    test_label_ids = [label_to_idx[l] for l in test_labels]

    print(f"  Number of intents: {num_intents}")
    print(f"  Intents: {unique_labels}")

    # Load pre-trained tokenizer and model
    print("\nLoading pre-trained DistilBERT...")
    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=num_intents,
    )
    model.to(device)

    # Create datasets
    print("Tokenizing...")
    train_dataset = IntentDataset(train_texts, train_label_ids, tokenizer, max_length)
    test_dataset = IntentDataset(test_texts, test_label_ids, tokenizer, max_length)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    # Optimizer and scheduler
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps,
    )

    # Training loop
    print(f"\nTraining for {epochs} epochs...")
    best_accuracy = 0.0

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for batch_idx, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}

            outputs = model(**batch)
            loss = outputs.loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)

        # Evaluate
        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for batch in test_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                predictions = torch.argmax(outputs.logits, dim=1)
                correct += (predictions == batch["labels"]).sum().item()
                total += len(batch["labels"])

        accuracy = correct / total
        print(f"  Epoch {epoch + 1}/{epochs} | Loss: {avg_loss:.4f} | Accuracy: {accuracy:.4f}")

        if accuracy > best_accuracy:
            best_accuracy = accuracy

    # Save model
    print(f"\nSaving model to {output_dir}...")
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Save label mapping
    config_path = os.path.join(output_dir, "intent_labels.json")
    with open(config_path, "w") as f:
        json.dump({
            "label_to_idx": label_to_idx,
            "idx_to_label": {v: k for k, v in label_to_idx.items()},
        }, f, indent=2)

    print(f"Label config saved to {config_path}")
    print(f"\nTraining complete! Best accuracy: {best_accuracy:.2%}")
    return model


if __name__ == "__main__":
    train_distilbert()