"""
API Routes for Intent Classification Service.
Defines all REST endpoints for prediction, feedback, health, and monitoring.
"""

import uuid
from flask import Blueprint, request, jsonify, current_app
from app.api.validators import (
    validate_predict_request,
    validate_batch_request,
    validate_feedback_request,
)
from app.utils.timing import RequestTimer
from configs.logging_config import get_logger

logger = get_logger(__name__)

api_bp = Blueprint("api", __name__)

# Simple in-memory metrics counter
_metrics = {
    "total_requests": 0,
    "cache_hits": 0,
    "cache_misses": 0,
    "default_queue_routes": 0,
    "feedback_received": 0,
    "errors": 0,
}


@api_bp.route("/predict", methods=["POST"])
def predict():
    """
    Classify customer query and return routing recommendation.

    POST /api/v1/predict
    Body: {"text": "My internet has been down since yesterday"}

    Returns: {
        "intent": "technical_support",
        "confidence": 0.94,
        "route_to": "tech_support_l1",
        "department": "Technical Support - Level 1",
        "model_version": "lstm-v1.0",
        "cached": false,
        "response_time_ms": 87,
        "request_id": "req-5f3a2b1c"
    }
    """
    timer = RequestTimer()
    request_id = f"req-{uuid.uuid4().hex[:8]}"
    _metrics["total_requests"] += 1

    # Step 1: Validate input
    timer.start("validation")
    data = request.get_json(silent=True)
    text, error = validate_predict_request(data)
    timer.stop("validation")

    if error:
        _metrics["errors"] += 1
        return jsonify({"error": error, "request_id": request_id}), 400

    # Step 2: Preprocess text
    timer.start("preprocessing")
    preprocessor = current_app.config.get("PREPROCESSOR")
    preprocessed = preprocessor.preprocess(text)
    cache_key = preprocessor.get_cache_key(text)
    timer.stop("preprocessing")

    # Step 3: Check cache
    timer.start("cache_lookup")
    cache = current_app.config.get("CACHE")
    cached_result = cache.get(cache_key)
    timer.stop("cache_lookup")

    if cached_result:
        _metrics["cache_hits"] += 1
        cached_result["request_id"] = request_id
        cached_result["response_time_ms"] = timer.get_total_ms()
        return jsonify(cached_result), 200

    _metrics["cache_misses"] += 1

    # Step 4: Model inference
    timer.start("inference")
    model_manager = current_app.config.get("MODEL_MANAGER")
    prediction = model_manager.predict(preprocessed)
    timer.stop("inference")

    # Step 5: Route based on confidence
    timer.start("routing")
    postgres = current_app.config.get("POSTGRES_CLIENT")
    intent = prediction["intent"]
    confidence = prediction["confidence"]
    threshold = postgres.get_confidence_threshold(intent)

    if confidence >= threshold:
        routing = postgres.get_routing(intent)
    else:
        routing = postgres.get_routing("general_inquiry")
        _metrics["default_queue_routes"] += 1

    timer.stop("routing")

    # Build response
    result = {
        "intent": intent,
        "confidence": confidence,
        "route_to": routing["queue"],
        "department": routing["department"],
        "priority": routing["priority"],
        "model_version": prediction.get("model_version", "unknown"),
        "cached": False,
        "request_id": request_id,
        "response_time_ms": timer.get_total_ms(),
    }

    # Step 6: Cache result
    timer.start("cache_store")
    cache.set(cache_key, result)
    timer.stop("cache_store")

    # Step 7: Log to MongoDB (non-blocking best effort)
    mongo = current_app.config.get("MONGO_CLIENT")
    if mongo:
        mongo.log_prediction({
            "request_id": request_id,
            "input_text": text,
            "preprocessed_text": preprocessed,
            "intent": intent,
            "confidence": confidence,
            "route_to": routing["queue"],
            "model_version": prediction.get("model_version"),
            "cached": False,
            "timing": timer.summary(),
        })

    # Step 8: Shadow inference (if enabled)
    shadow_runner = current_app.config.get("SHADOW_RUNNER")
    if shadow_runner and shadow_runner.should_run_shadow():
        shadow_runner.run_comparison(preprocessed, prediction)

    return jsonify(result), 200


@api_bp.route("/predict/batch", methods=["POST"])
def predict_batch():
    """
    Batch prediction for multiple queries.

    POST /api/v1/predict/batch
    Body: {"queries": [{"text": "..."}, {"text": "..."}]}
    """
    timer = RequestTimer()
    _metrics["total_requests"] += 1

    data = request.get_json(silent=True)
    queries, error = validate_batch_request(data)

    if error:
        _metrics["errors"] += 1
        return jsonify({"error": error}), 400

    results = []
    preprocessor = current_app.config.get("PREPROCESSOR")
    model_manager = current_app.config.get("MODEL_MANAGER")
    cache = current_app.config.get("CACHE")
    postgres = current_app.config.get("POSTGRES_CLIENT")

    for query in queries:
        request_id = f"req-{uuid.uuid4().hex[:8]}"
        text = query["text"]

        preprocessed = preprocessor.preprocess(text)
        cache_key = preprocessor.get_cache_key(text)

        # Check cache
        cached_result = cache.get(cache_key)
        if cached_result:
            cached_result["request_id"] = request_id
            results.append(cached_result)
            continue

        # Model inference
        prediction = model_manager.predict(preprocessed)
        intent = prediction["intent"]
        confidence = prediction["confidence"]
        threshold = postgres.get_confidence_threshold(intent)

        if confidence >= threshold:
            routing = postgres.get_routing(intent)
        else:
            routing = postgres.get_routing("general_inquiry")

        result = {
            "intent": intent,
            "confidence": confidence,
            "route_to": routing["queue"],
            "department": routing["department"],
            "model_version": prediction.get("model_version", "unknown"),
            "cached": False,
            "request_id": request_id,
        }

        cache.set(cache_key, result)
        results.append(result)

    return jsonify({
        "count": len(results),
        "results": results,
        "response_time_ms": timer.get_total_ms(),
    }), 200


@api_bp.route("/feedback", methods=["POST"])
def feedback():
    """
    Submit agent feedback on a prediction.

    POST /api/v1/feedback
    Body: {"request_id": "req-...", "correct_intent": "billing_inquiry", "agent_id": "..."}
    """
    data = request.get_json(silent=True)
    validated, error = validate_feedback_request(data)

    if error:
        return jsonify({"error": error}), 400

    mongo = current_app.config.get("MONGO_CLIENT")
    if mongo:
        mongo.log_feedback(validated)

    _metrics["feedback_received"] += 1

    return jsonify({
        "status": "feedback_recorded",
        "request_id": validated["request_id"],
    }), 200


@api_bp.route("/health", methods=["GET"])
def health():
    """
    Service health check.

    GET /api/v1/health
    """
    model_manager = current_app.config.get("MODEL_MANAGER")
    cache = current_app.config.get("CACHE")
    mongo = current_app.config.get("MONGO_CLIENT")
    postgres = current_app.config.get("POSTGRES_CLIENT")

    components = {
        "model": model_manager.get_model_info() if model_manager else {"status": "not_loaded"},
        "cache": cache.get_stats() if cache else {"status": "disabled"},
        "mongodb": mongo.get_status() if mongo else {"status": "disabled"},
        "postgres": postgres.get_status() if postgres else {"status": "disabled"},
    }

    # Overall status
    model_ok = model_manager is not None and model_manager.primary_model is not None
    all_healthy = model_ok  # Model is the only hard requirement

    return jsonify({
        "status": "healthy" if all_healthy else "degraded",
        "version": current_app.config.get("SERVICE_VERSION", "unknown"),
        "components": components,
    }), 200 if all_healthy else 503


@api_bp.route("/model/info", methods=["GET"])
def model_info():
    """
    Get current model information.

    GET /api/v1/model/info
    """
    model_manager = current_app.config.get("MODEL_MANAGER")
    if model_manager:
        return jsonify(model_manager.get_model_info()), 200
    return jsonify({"error": "No model loaded"}), 503


@api_bp.route("/metrics", methods=["GET"])
def metrics():
    """
    Service metrics for monitoring dashboards.

    GET /api/v1/metrics
    """
    cache = current_app.config.get("CACHE")
    shadow_runner = current_app.config.get("SHADOW_RUNNER")

    return jsonify({
        "service": dict(_metrics),
        "cache": cache.get_stats() if cache else {},
        "shadow": shadow_runner.get_stats() if shadow_runner else {},
    }), 200