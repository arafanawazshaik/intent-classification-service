"""
LSTM-based Intent Classifier (Phase 1: June 2018 - Oct 2019)
Bidirectional LSTM with word embeddings for intent classification.
Falls back to keyword-based prediction when trained model is unavailable.
"""

import os
import json
import numpy as np
from app.models.base import BaseIntentClassifier
from configs.logging_config import get_logger

logger = get_logger(__name__)


class LSTMIntentClassifier(BaseIntentClassifier):
    """
    LSTM intent classifier using Keras/TensorFlow.

    Architecture:
        Embedding(5000, 64) → Bidirectional LSTM(128) → Dense(64, relu) → Dense(9, softmax)

    When trained model files are unavailable, uses keyword-based mock prediction
    to allow development and testing without TensorFlow installed.
    """

    # Keywords associated with each intent (used for mock prediction)
    INTENT_KEYWORDS = {
        "billing_inquiry": [
            "bill", "charge", "payment", "invoice", "fee", "cost",
            "price", "pay", "due", "balance", "overcharge", "credit",
        ],
        "technical_support": [
            "internet", "slow", "down", "connect", "wifi", "wi-fi",
            "speed", "outage", "buffer", "lag", "disconnect", "drop",
        ],
        "plan_change": [
            "plan", "upgrade", "downgrade", "switch", "change", "package",
            "bundle", "tier", "data", "unlimited",
        ],
        "cancellation": [
            "cancel", "terminate", "end", "stop", "close", "discontinue",
            "quit", "leave", "disconnect service",
        ],
        "new_service": [
            "new", "add", "start", "subscribe", "signup", "activate",
            "get", "order", "install", "setup",
        ],
        "network_issue": [
            "network", "coverage", "signal", "tower", "dead zone",
            "no service", "bars", "reception", "dropped call",
        ],
        "device_support": [
            "phone", "device", "screen", "battery", "broken", "replace",
            "repair", "crack", "charger", "update", "frozen",
        ],
        "general_inquiry": [
            "question", "information", "info", "help", "know", "tell",
            "what", "how", "where", "when", "store", "hours",
        ],
        "complaint": [
            "complaint", "terrible", "awful", "worst", "angry", "upset",
            "frustrated", "unacceptable", "ridiculous", "manager",
            "supervisor", "escalate",
        ],
    }

    def __init__(self, model_path, version="lstm-v1.0"):
        """
        Initialize LSTM classifier.

        Args:
            model_path: Path to saved Keras .h5 model file.
            version: Model version string for tracking.
        """
        self.model_path = model_path
        self.version = version
        self.model = None
        self.tokenizer = None
        self.label_encoder = None
        self.max_sequence_length = 50
        self.is_mock = False

    def load(self):
        """
        Load LSTM model from disk. Falls back to mock if unavailable.
        """
        model_dir = os.path.dirname(self.model_path)
        tokenizer_path = os.path.join(model_dir, "tokenizer.json")
        label_encoder_path = os.path.join(model_dir, "label_encoder.json")

        if os.path.exists(self.model_path) and os.path.exists(tokenizer_path):
            try:
                # Try loading real Keras model
                from tensorflow import keras

                self.model = keras.models.load_model(self.model_path)

                with open(tokenizer_path, "r") as f:
                    tokenizer_config = json.load(f)
                    from tensorflow.keras.preprocessing.text import tokenizer_from_json
                    self.tokenizer = tokenizer_from_json(json.dumps(tokenizer_config))

                with open(label_encoder_path, "r") as f:
                    self.label_encoder = json.load(f)

                logger.info(f"LSTM model loaded from {self.model_path}")
                self.is_mock = False

            except ImportError:
                logger.warning("TensorFlow not installed, using mock LSTM prediction")
                self.is_mock = True
            except Exception as e:
                logger.error(f"Error loading LSTM model: {e}, falling back to mock")
                self.is_mock = True
        else:
            logger.warning(
                f"LSTM model files not found at {self.model_path}, using mock prediction"
            )
            self.is_mock = True

    def predict(self, preprocessed_text):
        """
        Classify preprocessed text into an intent.

        Args:
            preprocessed_text: Cleaned text from TextProcessor.

        Returns:
            dict with intent, confidence, and all_intents scores.
        """
        if not preprocessed_text:
            return {
                "intent": "general_inquiry",
                "confidence": 0.0,
                "all_intents": {label: 0.0 for label in self.INTENT_LABELS},
            }

        if self.is_mock:
            return self._mock_predict(preprocessed_text)

        return self._real_predict(preprocessed_text)

    def _real_predict(self, text):
        """Run inference with the actual Keras LSTM model."""
        from tensorflow.keras.preprocessing.sequence import pad_sequences

        # Tokenize and pad
        sequence = self.tokenizer.texts_to_sequences([text])
        padded = pad_sequences(sequence, maxlen=self.max_sequence_length, padding="post")

        # Predict
        probabilities = self.model.predict(padded, verbose=0)[0]

        # Map to intent labels
        all_intents = {}
        for idx, label in enumerate(self.INTENT_LABELS):
            encoder_idx = self.label_encoder.get(label, idx)
            if encoder_idx < len(probabilities):
                all_intents[label] = float(probabilities[encoder_idx])
            else:
                all_intents[label] = 0.0

        predicted_intent = max(all_intents, key=all_intents.get)

        return {
            "intent": predicted_intent,
            "confidence": round(all_intents[predicted_intent], 4),
            "all_intents": {k: round(v, 4) for k, v in all_intents.items()},
        }

    def _mock_predict(self, text):
        """
        Keyword-based mock prediction for development without TensorFlow.
        Scores each intent by counting keyword matches in the input text.
        """
        text_lower = text.lower()
        scores = {}

        for intent, keywords in self.INTENT_KEYWORDS.items():
            score = 0.0
            for keyword in keywords:
                if keyword in text_lower:
                    score += 0.25  # Each keyword match adds 25% confidence
            scores[intent] = min(score, 0.95)  # Cap at 95%

        # Ensure all intents have a score
        for label in self.INTENT_LABELS:
            if label not in scores:
                scores[label] = 0.0

        # If no keywords matched, default to general_inquiry
        if all(v == 0.0 for v in scores.values()):
            scores["general_inquiry"] = 0.3

        predicted_intent = max(scores, key=scores.get)

        return {
            "intent": predicted_intent,
            "confidence": round(scores[predicted_intent], 4),
            "all_intents": {k: round(v, 4) for k, v in scores.items()},
        }

    def get_model_info(self):
        """Return model metadata."""
        return {
            "type": "lstm",
            "version": self.version,
            "loaded": True,
            "is_mock": self.is_mock,
            "num_intents": len(self.INTENT_LABELS),
            "max_seq_length": self.max_sequence_length,
            "model_path": self.model_path,
        }