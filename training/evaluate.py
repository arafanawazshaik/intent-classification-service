"""
Model Evaluation Script.
Evaluates trained models on test data and generates classification report
and confusion matrix for analysis.

Works with both LSTM and DistilBERT models.
"""

import json
import argparse
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_test_data(filepath="data/test.jsonl"):
    """Load test dataset."""
    texts, labels = [], []
    with open(filepath, "r") as f:
        for line in f:
            example = json.loads(line.strip())
            texts.append(example["text"])
            labels.append(example["intent"])
    return texts, labels


def evaluate_mock_model(model_type="lstm"):
    """
    Evaluate mock model predictions on test data.
    Useful for testing the evaluation pipeline without trained models.
    """
    from app.preprocessing.text_processor import TextProcessor
    from app.models.lstm_classifier import LSTMIntentClassifier
    from app.models.distilbert_classifier import DistilBERTIntentClassifier

    print(f"Evaluating {model_type} mock model on test data...")
    print("=" * 60)

    # Load test data
    texts, true_labels = load_test_data()
    print(f"Test examples: {len(texts)}")

    # Initialize preprocessor
    preprocessor = TextProcessor()

    # Initialize model
    if model_type == "distilbert":
        model = DistilBERTIntentClassifier(
            model_path="models/saved/distilbert_intent_classifier"
        )
    else:
        model = LSTMIntentClassifier(
            model_path="models/saved/lstm_intent_classifier.h5"
        )
    model.load()

    # Run predictions
    predictions = []
    confidences = []
    correct = 0

    for text, true_label in zip(texts, true_labels):
        preprocessed = preprocessor.preprocess(text)
        result = model.predict(preprocessed)

        pred_label = result["intent"]
        confidence = result["confidence"]

        predictions.append(pred_label)
        confidences.append(confidence)

        if pred_label == true_label:
            correct += 1

    accuracy = correct / len(texts)
    avg_confidence = sum(confidences) / len(confidences)

    print(f"\nOverall Accuracy: {accuracy:.2%}")
    print(f"Average Confidence: {avg_confidence:.4f}")
    print(f"Model Type: {model_type}")
    print(f"Mock Mode: {model.is_mock}")

    # Per-intent breakdown
    intent_labels = sorted(set(true_labels))
    print(f"\n{'Intent':<25} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    print("-" * 65)

    for intent in intent_labels:
        # True positives, false positives, false negatives
        tp = sum(1 for p, t in zip(predictions, true_labels) if p == intent and t == intent)
        fp = sum(1 for p, t in zip(predictions, true_labels) if p == intent and t != intent)
        fn = sum(1 for p, t in zip(predictions, true_labels) if p != intent and t == intent)
        support = sum(1 for t in true_labels if t == intent)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        print(f"{intent:<25} {precision:>10.4f} {recall:>10.4f} {f1:>10.4f} {support:>10}")

    # Confusion matrix (text-based)
    print(f"\nConfusion Matrix:")
    print(f"{'':>20}", end="")
    for intent in intent_labels:
        print(f"{intent[:8]:>10}", end="")
    print()

    for true_intent in intent_labels:
        print(f"{true_intent[:20]:>20}", end="")
        for pred_intent in intent_labels:
            count = sum(
                1 for p, t in zip(predictions, true_labels)
                if p == pred_intent and t == true_intent
            )
            print(f"{count:>10}", end="")
        print()

    print(f"\n{'=' * 60}")
    print(f"Note: Mock model uses keyword matching, not learned features.")
    print(f"Real model accuracy will be significantly higher after training.")

    return accuracy


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate intent classification model")
    parser.add_argument(
        "--model", type=str, default="lstm",
        choices=["lstm", "distilbert"],
        help="Model type to evaluate",
    )
    args = parser.parse_args()

    evaluate_mock_model(model_type=args.model)