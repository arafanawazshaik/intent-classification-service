"""
Abstract Base Class for Intent Classification Models.
Defines the interface that all model implementations must follow.
"""

from abc import ABC, abstractmethod


class BaseIntentClassifier(ABC):
    """
    Abstract base class for intent classification models.

    Any model (LSTM, DistilBERT, etc.) must implement these methods.
    This ensures the ModelManager and API layer can work with any model
    without knowing its internal implementation.
    """

    # All supported intent labels (9 categories for telecom domain)
    INTENT_LABELS = [
        "billing_inquiry",
        "technical_support",
        "plan_change",
        "cancellation",
        "new_service",
        "network_issue",
        "device_support",
        "general_inquiry",
        "complaint",
    ]

    @abstractmethod
    def load(self):
        """
        Load model weights and any required artifacts (tokenizer, label encoder).
        Called once at application startup.

        Raises:
            FileNotFoundError: If model files are missing.
            RuntimeError: If model fails to load.
        """
        pass

    @abstractmethod
    def predict(self, preprocessed_text):
        """
        Classify preprocessed text into an intent category.

        Args:
            preprocessed_text: Cleaned, normalized text from TextProcessor.

        Returns:
            dict: {
                "intent": str,        # Predicted intent label
                "confidence": float,  # Prediction confidence (0.0 to 1.0)
                "all_intents": dict   # Confidence scores for all intents
            }
        """
        pass

    @abstractmethod
    def get_model_info(self):
        """
        Return metadata about the loaded model.

        Returns:
            dict: {
                "type": str,          # "lstm" or "distilbert"
                "version": str,       # Model version string
                "loaded": bool,       # Whether model is ready for inference
                "num_intents": int,   # Number of intent categories
                "max_seq_length": int # Maximum input sequence length
            }
        """
        pass