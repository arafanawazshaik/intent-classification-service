"""
Train LSTM Intent Classifier.
Trains a Bidirectional LSTM model on the generated training data.
Saves model, tokenizer, and label encoder for production use.

Requires: tensorflow>=2.2.0
"""

import json
import os
import numpy as np

# Check for TensorFlow before proceeding
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    HAS_TENSORFLOW = True
except ImportError:
    HAS_TENSORFLOW = False


def load_data(filepath):
    """Load JSONL training data."""
    texts, labels = [], []
    with open(filepath, "r") as f:
        for line in f:
            example = json.loads(line.strip())
            texts.append(example["text"])
            labels.append(example["intent"])
    return texts, labels


def train_lstm(
    train_path="data/train.jsonl",
    test_path="data/test.jsonl",
    output_dir="models/saved",
    max_words=5000,
    max_sequence_length=50,
    embedding_dim=64,
    lstm_units=128,
    epochs=20,
    batch_size=32,
):
    """
    Train Bidirectional LSTM intent classifier.

    Architecture:
        Embedding(5000, 64) → Bidirectional LSTM(128) → Dense(64, relu)
        → Dropout(0.5) → Dense(num_intents, softmax)
    """
    if not HAS_TENSORFLOW:
        print("=" * 60)
        print("TensorFlow is not installed.")
        print("To train the LSTM model, install TensorFlow:")
        print("  pip install tensorflow==2.2.0")
        print("")
        print("The service works without training using mock predictions.")
        print("This script is for when you want to train a real model.")
        print("=" * 60)
        return

    print("Loading training data...")
    train_texts, train_labels = load_data(train_path)
    test_texts, test_labels = load_data(test_path)
    print(f"  Train: {len(train_texts)} examples")
    print(f"  Test:  {len(test_texts)} examples")

    # Encode labels
    unique_labels = sorted(set(train_labels))
    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
    idx_to_label = {idx: label for label, idx in label_to_idx.items()}

    train_label_ids = np.array([label_to_idx[l] for l in train_labels])
    test_label_ids = np.array([label_to_idx[l] for l in test_labels])

    # Tokenize text
    print("Tokenizing...")
    tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
    tokenizer.fit_on_texts(train_texts)

    train_sequences = tokenizer.texts_to_sequences(train_texts)
    test_sequences = tokenizer.texts_to_sequences(test_texts)

    train_padded = pad_sequences(train_sequences, maxlen=max_sequence_length, padding="post")
    test_padded = pad_sequences(test_sequences, maxlen=max_sequence_length, padding="post")

    num_intents = len(unique_labels)
    vocab_size = min(max_words, len(tokenizer.word_index) + 1)

    print(f"  Vocabulary size: {vocab_size}")
    print(f"  Number of intents: {num_intents}")
    print(f"  Intents: {unique_labels}")

    # Build model
    print("\nBuilding LSTM model...")
    model = keras.Sequential([
        keras.layers.Embedding(vocab_size, embedding_dim, input_length=max_sequence_length),
        keras.layers.Bidirectional(keras.layers.LSTM(lstm_units, dropout=0.2, recurrent_dropout=0.2)),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(num_intents, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.summary()

    # Train
    print("\nTraining...")
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True
    )

    history = model.fit(
        train_padded, train_label_ids,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(test_padded, test_label_ids),
        callbacks=[early_stop],
        verbose=1,
    )

    # Evaluate
    print("\nEvaluating...")
    test_loss, test_acc = model.evaluate(test_padded, test_label_ids, verbose=0)
    print(f"  Test Loss:     {test_loss:.4f}")
    print(f"  Test Accuracy: {test_acc:.4f}")

    # Save model
    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, "lstm_intent_classifier.h5")
    model.save(model_path)
    print(f"\nModel saved to {model_path}")

    # Save tokenizer
    tokenizer_path = os.path.join(output_dir, "tokenizer.json")
    tokenizer_json = tokenizer.to_json()
    with open(tokenizer_path, "w") as f:
        f.write(tokenizer_json)
    print(f"Tokenizer saved to {tokenizer_path}")

    # Save label encoder
    label_encoder_path = os.path.join(output_dir, "label_encoder.json")
    with open(label_encoder_path, "w") as f:
        json.dump(label_to_idx, f, indent=2)
    print(f"Label encoder saved to {label_encoder_path}")

    print(f"\nTraining complete! Accuracy: {test_acc:.2%}")
    return model, history


if __name__ == "__main__":
    train_lstm()