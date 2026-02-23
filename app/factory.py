"""
Flask Application Factory.
Creates and configures the Flask app with all components initialized.
"""

from flask import Flask
from configs.config import get_config
from configs.logging_config import setup_logging, get_logger


def create_app(config=None):
    """
    Create and configure the Flask application.

    This factory pattern allows creating multiple app instances
    (useful for testing with different configurations).

    Args:
        config: Optional configuration object. If None, auto-detects
                from FLASK_ENV environment variable.

    Returns:
        Flask: Configured Flask application instance.
    """
    # Get configuration
    if config is None:
        config = get_config()

    # Setup logging
    setup_logging(config.LOG_LEVEL)
    logger = get_logger(__name__)
    logger.info(f"Creating app with config: {config.__class__.__name__}")

    # Create Flask app
    app = Flask(__name__)

    # Load config into Flask
    for key in dir(config):
        if key.isupper():
            app.config[key] = getattr(config, key)

    # Initialize preprocessor
    logger.info("Initializing text preprocessor...")
    from app.preprocessing.text_processor import TextProcessor
    preprocessor = TextProcessor(
        spacy_model=config.SPACY_MODEL,
        max_length=config.MAX_INPUT_LENGTH,
    )
    app.config["PREPROCESSOR"] = preprocessor

    # Initialize model manager
    logger.info("Loading ML models...")
    from app.models.model_manager import ModelManager
    model_manager = ModelManager(config)
    model_manager.load_models()
    app.config["MODEL_MANAGER"] = model_manager

    # Initialize cache
    logger.info("Initializing cache...")
    if config.CACHE_ENABLED:
        from app.caching.redis_cache import RedisCache
        cache = RedisCache(
            host=config.REDIS_HOST,
            port=config.REDIS_PORT,
            db=config.REDIS_DB,
            password=config.REDIS_PASSWORD,
            ttl=config.CACHE_TTL_SECONDS,
        )
    else:
        from app.caching.redis_cache import NoOpCache
        cache = NoOpCache()
        logger.info("Caching disabled by configuration")
    app.config["CACHE"] = cache

    # Initialize MongoDB client
    logger.info("Connecting to MongoDB...")
    from app.database.mongo_client import MongoClient
    mongo = MongoClient(
        uri=config.MONGO_URI,
        db_name=config.MONGO_DB_NAME,
    )
    app.config["MONGO_CLIENT"] = mongo

    # Initialize PostgreSQL client
    logger.info("Connecting to PostgreSQL...")
    from app.database.postgres_client import PostgresClient
    postgres = PostgresClient(
        host=config.POSTGRES_HOST,
        port=config.POSTGRES_PORT,
        dbname=config.POSTGRES_DB,
        user=config.POSTGRES_USER,
        password=config.POSTGRES_PASSWORD,
    )
    app.config["POSTGRES_CLIENT"] = postgres

    # Initialize shadow inference runner (if enabled)
    shadow_runner = None
    if config.SHADOW_MODE_ENABLED and model_manager.shadow_model:
        from app.models.shadow_inference import ShadowInferenceRunner
        shadow_runner = ShadowInferenceRunner(
            model_manager=model_manager,
            mongo_client=mongo,
            sample_rate=config.SHADOW_SAMPLE_RATE,
        )
        logger.info(
            f"Shadow inference enabled (sample rate: {config.SHADOW_SAMPLE_RATE})"
        )
    app.config["SHADOW_RUNNER"] = shadow_runner

    # Register blueprints
    from app.api.routes import api_bp
    app.register_blueprint(api_bp, url_prefix=config.API_PREFIX)

    # Register error handlers
    from app.api.error_handlers import register_error_handlers
    register_error_handlers(app)

    logger.info(
        f"App ready | Model: {config.MODEL_TYPE} | "
        f"Cache: {'enabled' if config.CACHE_ENABLED else 'disabled'} | "
        f"Shadow: {'enabled' if config.SHADOW_MODE_ENABLED else 'disabled'}"
    )

    return app