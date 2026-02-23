"""
Global Error Handlers for the Flask API.
Ensures all errors return consistent JSON responses.
"""

from flask import jsonify
from configs.logging_config import get_logger

logger = get_logger(__name__)


def register_error_handlers(app):
    """
    Register error handlers on the Flask app.

    Args:
        app: Flask application instance.
    """

    @app.errorhandler(400)
    def bad_request(error):
        logger.warning(f"Bad request: {error}")
        return jsonify({
            "error": "bad_request",
            "message": str(error.description) if hasattr(error, "description") else "Bad request",
            "status_code": 400,
        }), 400

    @app.errorhandler(404)
    def not_found(error):
        return jsonify({
            "error": "not_found",
            "message": "The requested endpoint does not exist",
            "status_code": 404,
        }), 404

    @app.errorhandler(405)
    def method_not_allowed(error):
        return jsonify({
            "error": "method_not_allowed",
            "message": "HTTP method not allowed for this endpoint",
            "status_code": 405,
        }), 405

    @app.errorhandler(429)
    def rate_limited(error):
        return jsonify({
            "error": "rate_limited",
            "message": "Too many requests. Please try again later.",
            "status_code": 429,
        }), 429

    @app.errorhandler(500)
    def internal_error(error):
        logger.error(f"Internal server error: {error}", exc_info=True)
        return jsonify({
            "error": "internal_server_error",
            "message": "An unexpected error occurred. Please try again.",
            "status_code": 500,
        }), 500