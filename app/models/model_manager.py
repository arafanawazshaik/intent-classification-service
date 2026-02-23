"""
Model Manager - Loads and manages the active classification model.
Provides a unified interface so the API layer doesn't need to know
which model implementation is running.
"""

from app.models.lstm_classifier import LSTMIntentClassifier
from app.models.distilbert_classifier import DistilBERTIntentClassifier
from configs.logging_config import get_logger

logger = get_logger(__name__)


class ModelManager:
    """
    Manages model loading and provides unified prediction interface.

    Supports:
        - Loading primary model (LSTM or DistilBERT) based on config
        - Optional shadow model for A/B comparison during migration
        - Model version tracking
    """

    def __init__(self, config):
        """
        Initialize the model manager.

        Args:
            config: Application configuration object with model settings.
        """
        self.config = config
        self.primary_model = None
        self.shadow_model = None

    def load_models(self):
        """
        Load the primary model (and optional shadow model).
        Called once at application startup.
        """
        model_type = self.config.MODEL_TYPE

        # Load primary model
        if model_type == "distilbert":
            self.primary_model = DistilBERTIntentClassifier(
                model_path=self.config.DISTILBERT_MODEL_PATH,
                version=self.config.MODEL_VERSION,
            )
        else:
            self.primary_model = LSTMIntentClassifier(
                model_path=self.config.LSTM_MODEL_PATH,
                version=self.config.MODEL_VERSION,
            )

        self.primary_model.load()
        logger.info(
            f"Primary model loaded: {model_type} "
            f"(mock={self.primary_model.is_mock})"
        )

        # Load shadow model if shadow mode is enabled
        if self.config.SHADOW_MODE_ENABLED:
            self._load_shadow_model(model_type)

    def _load_shadow_model(self, primary_type):
        """Load the opposite model as shadow for A/B comparison."""
        try:
            if primary_type == "lstm":
                self.shadow_model = DistilBERTIntentClassifier(
                    model_path=self.config.DISTILBERT_MODEL_PATH,
                    version="distilbert-shadow",
                )
            else:
                self.shadow_model = LSTMIntentClassifier(
                    model_path=self.config.LSTM_MODEL_PATH,
                    version="lstm-shadow",
                )

            self.shadow_model.load()
            logger.info(
                f"Shadow model loaded: "
                f"{self.shadow_model.get_model_info()['type']} "
                f"(mock={self.shadow_model.is_mock})"
            )
        except Exception as e:
            logger.error(f"Failed to load shadow model: {e}")
            self.shadow_model = None

    def predict(self, preprocessed_text):
        """
        Run prediction using the primary model.

        Args:
            preprocessed_text: Cleaned text from TextProcessor.

        Returns:
            dict: Prediction result with intent, confidence, all_intents.
        """
        if self.primary_model is None:
            logger.error("No model loaded!")
            return {
                "intent": "general_inquiry",
                "confidence": 0.0,
                "all_intents": {},
            }

        result = self.primary_model.predict(preprocessed_text)
        result["model_version"] = self.primary_model.version
        return result

    def get_model_info(self):
        """Get info about loaded models."""
        info = {
            "primary": (
                self.primary_model.get_model_info()
                if self.primary_model
                else None
            ),
            "shadow": (
                self.shadow_model.get_model_info()
                if self.shadow_model
                else None
            ),
            "shadow_mode_enabled": self.config.SHADOW_MODE_ENABLED,
        }
        return info