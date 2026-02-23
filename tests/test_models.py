"""Tests for ML model inference."""

import pytest
from app.models.base import BaseIntentClassifier


class TestLSTMClassifier:
    """Test LSTM mock model predictions."""

    def test_model_loads(self, lstm_model):
        """Test that model loads (in mock mode)."""
        assert lstm_model.is_mock is True
        info = lstm_model.get_model_info()
        assert info["type"] == "lstm"
        assert info["loaded"] is True

    def test_prediction_structure(self, lstm_model):
        """Test that predictions have correct structure."""
        result = lstm_model.predict("my internet is down")
        assert "intent" in result
        assert "confidence" in result
        assert "all_intents" in result
        assert isinstance(result["confidence"], float)
        assert 0.0 <= result["confidence"] <= 1.0

    def test_billing_prediction(self, lstm_model):
        """Test billing keywords trigger billing intent."""
        result = lstm_model.predict("my bill charge payment is wrong")
        assert result["intent"] == "billing_inquiry"
        assert result["confidence"] > 0.5

    def test_technical_support_prediction(self, lstm_model):
        """Test technical keywords trigger tech support intent."""
        result = lstm_model.predict("internet slow speed dropping")
        assert result["intent"] == "technical_support"
        assert result["confidence"] > 0.5

    def test_cancellation_prediction(self, lstm_model):
        """Test cancellation keywords trigger cancellation intent."""
        result = lstm_model.predict("cancel terminate end my service")
        assert result["intent"] == "cancellation"
        assert result["confidence"] > 0.5

    def test_complaint_prediction(self, lstm_model):
        """Test complaint keywords trigger complaint intent."""
        result = lstm_model.predict("terrible awful frustrated manager escalate")
        assert result["intent"] == "complaint"
        assert result["confidence"] > 0.5

    def test_empty_input(self, lstm_model):
        """Test that empty input returns general_inquiry."""
        result = lstm_model.predict("")
        assert result["intent"] == "general_inquiry"
        assert result["confidence"] == 0.0

    def test_no_keywords_match(self, lstm_model):
        """Test that unrecognized input defaults to general_inquiry."""
        result = lstm_model.predict("asdfghjkl random gibberish xyz")
        assert result["intent"] == "general_inquiry"

    def test_all_intents_present(self, lstm_model):
        """Test that all_intents contains all 9 categories."""
        result = lstm_model.predict("test query")
        assert len(result["all_intents"]) == 9
        for label in BaseIntentClassifier.INTENT_LABELS:
            assert label in result["all_intents"]

    def test_confidence_cap(self, lstm_model):
        """Test that confidence doesn't exceed cap."""
        result = lstm_model.predict(
            "bill charge payment invoice fee cost price pay due balance overcharge credit"
        )
        assert result["confidence"] <= 0.95


class TestDistilBERTClassifier:
    """Test DistilBERT mock model predictions."""

    def test_model_loads(self, distilbert_model):
        """Test that model loads (in mock mode)."""
        assert distilbert_model.is_mock is True
        info = distilbert_model.get_model_info()
        assert info["type"] == "distilbert"

    def test_prediction_structure(self, distilbert_model):
        """Test that predictions have correct structure."""
        result = distilbert_model.predict("my internet is down")
        assert "intent" in result
        assert "confidence" in result
        assert "all_intents" in result

    def test_higher_confidence_than_lstm(self, lstm_model, distilbert_model):
        """Test that DistilBERT mock gives slightly higher confidence."""
        text = "my bill is too high"
        lstm_result = lstm_model.predict(text)
        bert_result = distilbert_model.predict(text)
        # DistilBERT mock uses 0.28 per keyword vs LSTM's 0.25
        assert bert_result["confidence"] >= lstm_result["confidence"]