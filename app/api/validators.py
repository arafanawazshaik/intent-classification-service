"""
Input Validation for API Requests.
Validates and sanitizes all incoming data before it reaches the model.
"""

import re
from app.models.base import BaseIntentClassifier


# Valid intent labels for feedback validation
VALID_INTENTS = set(BaseIntentClassifier.INTENT_LABELS)

# Input constraints
MIN_TEXT_LENGTH = 3
MAX_TEXT_LENGTH = 1000
MAX_BATCH_SIZE = 10


def validate_predict_request(data):
    """
    Validate a single prediction request.

    Args:
        data: Parsed JSON request body.

    Returns:
        tuple: (sanitized_text, error_message)
               error_message is None if validation passes.
    """
    if not data:
        return None, "Request body is required (JSON with 'text' field)"

    text = data.get("text")

    if text is None:
        return None, "'text' field is required"

    if not isinstance(text, str):
        return None, "'text' must be a string"

    # Strip and check length
    text = text.strip()

    if len(text) < MIN_TEXT_LENGTH:
        return None, f"'text' must be at least {MIN_TEXT_LENGTH} characters"

    if len(text) > MAX_TEXT_LENGTH:
        return None, f"'text' must not exceed {MAX_TEXT_LENGTH} characters"

    # Basic sanitization — remove control characters
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    return text, None


def validate_batch_request(data):
    """
    Validate a batch prediction request.

    Args:
        data: Parsed JSON request body with 'queries' list.

    Returns:
        tuple: (validated_queries, error_message)
               error_message is None if validation passes.
    """
    if not data:
        return None, "Request body is required"

    queries = data.get("queries")

    if not queries:
        return None, "'queries' list is required and cannot be empty"

    if not isinstance(queries, list):
        return None, "'queries' must be a list"

    if len(queries) > MAX_BATCH_SIZE:
        return None, f"Batch size cannot exceed {MAX_BATCH_SIZE}"

    validated = []
    for i, query in enumerate(queries):
        if not isinstance(query, dict):
            return None, f"Query at index {i} must be an object with 'text' field"

        text, error = validate_predict_request(query)
        if error:
            return None, f"Query at index {i}: {error}"

        validated.append({"text": text, "session_id": query.get("session_id")})

    return validated, None


def validate_feedback_request(data):
    """
    Validate agent feedback on a prediction.

    Args:
        data: Parsed JSON request body.

    Returns:
        tuple: (validated_data, error_message)
               error_message is None if validation passes.
    """
    if not data:
        return None, "Request body is required"

    request_id = data.get("request_id")
    correct_intent = data.get("correct_intent")

    if not request_id:
        return None, "'request_id' is required"

    if not correct_intent:
        return None, "'correct_intent' is required"

    if correct_intent not in VALID_INTENTS:
        return None, (
            f"'{correct_intent}' is not a valid intent. "
            f"Valid intents: {sorted(VALID_INTENTS)}"
        )

    return {
        "request_id": request_id,
        "correct_intent": correct_intent,
        "agent_id": data.get("agent_id", "unknown"),
        "notes": data.get("notes", ""),
    }, None