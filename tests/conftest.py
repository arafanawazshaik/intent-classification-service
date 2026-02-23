"""
Pytest Fixtures for Intent Classification Service Tests.
Provides reusable test configuration, app instances, and mock objects.
"""

import pytest
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.factory import create_app
from configs.config import TestingConfig


@pytest.fixture
def app():
    """Create application instance for testing."""
    test_config = TestingConfig()
    app = create_app(config=test_config)
    app.config["TESTING"] = True
    yield app


@pytest.fixture
def client(app):
    """Create test client for API testing."""
    return app.test_client()


@pytest.fixture
def preprocessor():
    """Create a TextProcessor instance."""
    from app.preprocessing.text_processor import TextProcessor
    return TextProcessor()


@pytest.fixture
def lstm_model():
    """Create an LSTM classifier (mock mode)."""
    from app.models.lstm_classifier import LSTMIntentClassifier
    model = LSTMIntentClassifier(
        model_path="models/saved/lstm_intent_classifier.h5"
    )
    model.load()
    return model


@pytest.fixture
def distilbert_model():
    """Create a DistilBERT classifier (mock mode)."""
    from app.models.distilbert_classifier import DistilBERTIntentClassifier
    model = DistilBERTIntentClassifier(
        model_path="models/saved/distilbert_intent_classifier"
    )
    model.load()
    return model