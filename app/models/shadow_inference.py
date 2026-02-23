"""
Shadow Inference Runner for A/B Model Comparison.
During LSTM → DistilBERT migration, runs both models on a sample of traffic
and logs comparison results without affecting production responses.
"""

import random
import datetime
from configs.logging_config import get_logger

logger = get_logger(__name__)


class ShadowInferenceRunner:
    """
    Runs shadow model alongside primary model for comparison.

    Only the primary model's result is returned to the caller.
    Shadow results are logged for offline analysis of agreement rates.
    """

    def __init__(self, model_manager, mongo_client=None, sample_rate=0.1):
        """
        Initialize shadow inference runner.

        Args:
            model_manager: ModelManager with primary and shadow models loaded.
            mongo_client: MongoClient for logging comparisons.
            sample_rate: Fraction of requests to run shadow inference (0.0 to 1.0).
        """
        self.model_manager = model_manager
        self.mongo_client = mongo_client
        self.sample_rate = sample_rate

        # Running statistics
        self.total_comparisons = 0
        self.agreements = 0
        self.disagreements = 0

    def should_run_shadow(self):
        """Determine if this request should run shadow inference."""
        if self.model_manager.shadow_model is None:
            return False
        return random.random() < self.sample_rate

    def run_comparison(self, preprocessed_text, primary_result):
        """
        Run shadow model and compare with primary result.

        Args:
            preprocessed_text: Cleaned text that was sent to primary model.
            primary_result: Result dict from the primary model.

        Returns:
            dict: Comparison results (logged, not returned to caller).
        """
        try:
            shadow_result = self.model_manager.shadow_model.predict(preprocessed_text)

            self.total_comparisons += 1

            # Compare predictions
            primary_intent = primary_result.get("intent")
            shadow_intent = shadow_result.get("intent")
            agreed = primary_intent == shadow_intent

            if agreed:
                self.agreements += 1
            else:
                self.disagreements += 1

            comparison = {
                "timestamp": datetime.datetime.utcnow().isoformat(),
                "primary_intent": primary_intent,
                "primary_confidence": primary_result.get("confidence", 0),
                "shadow_intent": shadow_intent,
                "shadow_confidence": shadow_result.get("confidence", 0),
                "agreed": agreed,
                "confidence_delta": abs(
                    primary_result.get("confidence", 0)
                    - shadow_result.get("confidence", 0)
                ),
            }

            # Log to MongoDB if available
            if self.mongo_client and self.mongo_client.connected:
                try:
                    self.mongo_client.db.shadow_comparisons.insert_one(comparison)
                except Exception as e:
                    logger.error(f"Failed to log shadow comparison: {e}")

            if not agreed:
                logger.info(
                    f"Shadow DISAGREEMENT: primary={primary_intent} "
                    f"({primary_result.get('confidence', 0):.2f}) vs "
                    f"shadow={shadow_intent} "
                    f"({shadow_result.get('confidence', 0):.2f})"
                )

            return comparison

        except Exception as e:
            logger.error(f"Shadow inference failed: {e}")
            return None

    def get_stats(self):
        """Get shadow inference comparison statistics."""
        total = self.total_comparisons
        agreement_rate = (self.agreements / total * 100) if total > 0 else 0.0

        return {
            "total_comparisons": total,
            "agreements": self.agreements,
            "disagreements": self.disagreements,
            "agreement_rate_percent": round(agreement_rate, 2),
            "sample_rate": self.sample_rate,
        }