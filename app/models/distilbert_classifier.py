"""
DistilBERT-based Intent Classifier (Phase 2: Oct 2019 - May 2020)
Fine-tuned DistilBERT for intent classification using HuggingFace Transformers.
Falls back to keyword-based prediction when model/libraries unavailable.
"""

import os
import json
import numpy as np
from app.models.base import BaseIntentClassifier
from configs.logging_config import get_logger

logger = get_logger(__name__)


class DistilBERTIntentClassifier(BaseIntentClassifier):
    """
    DistilBERT intent classifier using HuggingFace Transformers.

    Architecture:
        DistilBERT(base-uncased) → Linear(768, 9) → Softmax

    Token limit set to 128 (not default 512) to keep inference under 300ms
    on CPU. Customer queries rarely exceed 50 tokens.
    """

    # Same keywords as LSTM but with slightly higher confidence per match
    # (simulating DistilBERT's better contextual understanding)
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

    def __init__(self, model_path, version="distilbert-v2.1"):
        """
        Initialize DistilBERT classifier.

        Args:
            model_path: Path to saved model directory.
            version: Model version string for tracking.
        """
        self.model_path = model_path
        self.version = version
        self.model = None
        self.tokenizer = None
        self.max_sequence_length = 128  # Truncated from 512 for latency
        self.is_mock = False

    def load(self):
        """
        Load DistilBERT model from disk. Falls back to mock if unavailable.
        """
        config_path = os.path.join(self.model_path, "config.json")

        if os.path.exists(self.model_path) and os.path.exists(config_path):
            try:
                from transformers import (
                    DistilBertForSequenceClassification,
                    DistilBertTokenizer,
                )

                self.tokenizer = DistilBertTokenizer.from_pretrained(self.model_path)
                self.model = DistilBertForSequenceClassification.from_pretrained(
                    self.model_path
                )
                self.model.eval()

                logger.info(f"DistilBERT model loaded from {self.model_path}")
                self.is_mock = False

            except ImportError:
                logger.warning(
                    "Transformers/PyTorch not installed, using mock DistilBERT prediction"
                )
                self.is_mock = True
            except Exception as e:
                logger.error(
                    f"Error loading DistilBERT model: {e}, falling back to mock"
                )
                self.is_mock = True
        else:
            logger.warning(
                f"DistilBERT model not found at {self.model_path}, using mock prediction"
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
        """Run inference with the actual DistilBERT model."""
        import torch

        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=self.max_sequence_length,
            truncation=True,
            padding="max_length",
        )

        # Predict
        with torch.no_grad():
            outputs = self.model(**inputs)
            probabilities = torch.softmax(outputs.logits, dim=1)[0]

        # Map to intent labels
        all_intents = {}
        for idx, label in enumerate(self.INTENT_LABELS):
            if idx < len(probabilities):
                all_intents[label] = float(probabilities[idx])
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
        Keyword-based mock prediction for development without PyTorch.
        Slightly higher confidence per keyword than LSTM mock (simulates
        DistilBERT's better contextual understanding).
        """
        text_lower = text.lower()
        scores = {}

        for intent, keywords in self.INTENT_KEYWORDS.items():
            score = 0.0
            for keyword in keywords:
                if keyword in text_lower:
                    score += 0.28  # Higher than LSTM's 0.25 per match
            scores[intent] = min(score, 0.97)  # Higher cap than LSTM's 0.95

        # Ensure all intents have a score
        for label in self.INTENT_LABELS:
            if label not in scores:
                scores[label] = 0.0

        # If no keywords matched, default to general_inquiry
        if all(v == 0.0 for v in scores.values()):
            scores["general_inquiry"] = 0.35

        predicted_intent = max(scores, key=scores.get)

        return {
            "intent": predicted_intent,
            "confidence": round(scores[predicted_intent], 4),
            "all_intents": {k: round(v, 4) for k, v in scores.items()},
        }

    def get_model_info(self):
        """Return model metadata."""
        return {
            "type": "distilbert",
            "version": self.version,
            "loaded": True,
            "is_mock": self.is_mock,
            "num_intents": len(self.INTENT_LABELS),
            "max_seq_length": self.max_sequence_length,
            "model_path": self.model_path,
        }