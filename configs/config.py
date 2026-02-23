"""
Application Configuration
Supports environment-based configuration for development, testing, and production.
"""

import os


class BaseConfig:
    """Base configuration shared across all environments."""

    # Flask
    SECRET_KEY = os.environ.get("SECRET_KEY", "telecom-intent-service-2019")
    DEBUG = False
    TESTING = False

    # Service
    SERVICE_NAME = "intent-classification-service"
    SERVICE_VERSION = "2.1.0"
    API_PREFIX = "/api/v1"

    # Model Configuration
    MODEL_TYPE = os.environ.get("MODEL_TYPE", "lstm")  # "lstm" or "distilbert"
    MODEL_DIR = os.environ.get("MODEL_DIR", "./models/saved")
    LSTM_MODEL_PATH = os.path.join(MODEL_DIR, "lstm_intent_classifier.h5")
    DISTILBERT_MODEL_PATH = os.path.join(MODEL_DIR, "distilbert_intent_classifier")
    MODEL_VERSION = os.environ.get("MODEL_VERSION", "lstm-v1.0")

    # Inference
    MAX_INPUT_LENGTH = 256
    CONFIDENCE_THRESHOLD = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.65"))
    DEFAULT_ROUTE = "general_queue"
    BATCH_MAX_SIZE = 10

    # Shadow Mode (run both models, compare results)
    SHADOW_MODE_ENABLED = os.environ.get("SHADOW_MODE", "false").lower() == "true"
    SHADOW_SAMPLE_RATE = float(os.environ.get("SHADOW_SAMPLE_RATE", "0.1"))

    # spaCy
    SPACY_MODEL = "en_core_web_sm"

    # Redis
    REDIS_HOST = os.environ.get("REDIS_HOST", "localhost")
    REDIS_PORT = int(os.environ.get("REDIS_PORT", 6379))
    REDIS_DB = int(os.environ.get("REDIS_DB", 0))
    REDIS_PASSWORD = os.environ.get("REDIS_PASSWORD", None)
    CACHE_TTL_SECONDS = int(os.environ.get("CACHE_TTL", 3600))
    CACHE_ENABLED = os.environ.get("CACHE_ENABLED", "true").lower() == "true"

    # MongoDB
    MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017")
    MONGO_DB_NAME = os.environ.get("MONGO_DB_NAME", "intent_predictions")
    MONGO_COLLECTION_PREDICTIONS = "predictions"
    MONGO_COLLECTION_FEEDBACK = "feedback"

    # PostgreSQL
    POSTGRES_HOST = os.environ.get("POSTGRES_HOST", "localhost")
    POSTGRES_PORT = int(os.environ.get("POSTGRES_PORT", 5432))
    POSTGRES_DB = os.environ.get("POSTGRES_DB", "intent_config")
    POSTGRES_USER = os.environ.get("POSTGRES_USER", "intent_service")
    POSTGRES_PASSWORD = os.environ.get("POSTGRES_PASSWORD", "intent_pass_2019")

    @property
    def POSTGRES_URI(self):
        return (
            f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    # Elasticsearch
    ELASTICSEARCH_HOST = os.environ.get("ELASTICSEARCH_HOST", "localhost")
    ELASTICSEARCH_PORT = int(os.environ.get("ELASTICSEARCH_PORT", 9200))

    @property
    def ELASTICSEARCH_URI(self):
        return f"http://{self.ELASTICSEARCH_HOST}:{self.ELASTICSEARCH_PORT}"

    # Logging
    LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")
    LOG_FORMAT = "json"


class DevelopmentConfig(BaseConfig):
    """Development environment configuration."""

    DEBUG = True
    LOG_LEVEL = "DEBUG"
    MODEL_TYPE = "lstm"
    MODEL_DIR = os.environ.get("MODEL_DIR", "./models/saved")
    LSTM_MODEL_PATH = os.path.join(MODEL_DIR, "lstm_intent_classifier.h5")
    DISTILBERT_MODEL_PATH = os.path.join(MODEL_DIR, "distilbert_intent_classifier")


class TestingConfig(BaseConfig):
    """Testing environment configuration."""

    TESTING = True
    DEBUG = True
    CACHE_ENABLED = False
    MONGO_DB_NAME = "intent_predictions_test"
    POSTGRES_DB = "intent_config_test"
    MODEL_TYPE = "lstm"
    MODEL_DIR = os.environ.get("MODEL_DIR", "./models/saved")
    LSTM_MODEL_PATH = os.path.join(MODEL_DIR, "lstm_intent_classifier.h5")
    DISTILBERT_MODEL_PATH = os.path.join(MODEL_DIR, "distilbert_intent_classifier")


class ProductionConfig(BaseConfig):
    """Production environment configuration."""

    DEBUG = False
    LOG_LEVEL = "WARNING"
    MODEL_TYPE = os.environ.get("MODEL_TYPE", "distilbert")
    CONFIDENCE_THRESHOLD = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.70"))


config_by_name = {
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "production": ProductionConfig,
}


def get_config():
    """Get configuration based on FLASK_ENV environment variable."""
    env = os.environ.get("FLASK_ENV", "development")
    return config_by_name.get(env, DevelopmentConfig)()