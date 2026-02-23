"""Tests for API endpoints."""

import json
import pytest


class TestPredictEndpoint:
    """Test POST /api/v1/predict."""

    def test_successful_prediction(self, client):
        """Test valid prediction request."""
        response = client.post(
            "/api/v1/predict",
            data=json.dumps({"text": "my bill is too high"}),
            content_type="application/json",
        )
        assert response.status_code == 200
        data = json.loads(response.data)
        assert "intent" in data
        assert "confidence" in data
        assert "route_to" in data
        assert "request_id" in data
        assert data["request_id"].startswith("req-")

    def test_missing_text_field(self, client):
        """Test request without text field."""
        response = client.post(
            "/api/v1/predict",
            data=json.dumps({"query": "wrong field name"}),
            content_type="application/json",
        )
        assert response.status_code == 400
        data = json.loads(response.data)
        assert "error" in data

    def test_empty_text(self, client):
        """Test request with empty text."""
        response = client.post(
            "/api/v1/predict",
            data=json.dumps({"text": ""}),
            content_type="application/json",
        )
        assert response.status_code == 400

    def test_no_json_body(self, client):
        """Test request without JSON body."""
        response = client.post("/api/v1/predict")
        assert response.status_code == 400

    def test_text_too_long(self, client):
        """Test request with text exceeding max length."""
        response = client.post(
            "/api/v1/predict",
            data=json.dumps({"text": "a" * 10000}),
            content_type="application/json",
        )
        # Should either truncate and process or reject
        assert response.status_code in (200, 400)

    def test_response_has_timing(self, client):
        """Test that response includes response time."""
        response = client.post(
            "/api/v1/predict",
            data=json.dumps({"text": "I want to cancel my service"}),
            content_type="application/json",
        )
        data = json.loads(response.data)
        assert "response_time_ms" in data
        assert data["response_time_ms"] >= 0


class TestBatchEndpoint:
    """Test POST /api/v1/predict/batch."""

    def test_batch_prediction(self, client):
        """Test valid batch prediction request."""
        response = client.post(
            "/api/v1/predict/batch",
            data=json.dumps({
                "queries": [
                    {"text": "my bill is too high"},
                    {"text": "my internet is down"},
                ]
            }),
            content_type="application/json",
        )
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data["count"] == 2
        assert len(data["results"]) == 2

    def test_empty_batch(self, client):
        """Test batch with no queries."""
        response = client.post(
            "/api/v1/predict/batch",
            data=json.dumps({"queries": []}),
            content_type="application/json",
        )
        assert response.status_code == 400


class TestFeedbackEndpoint:
    """Test POST /api/v1/feedback."""

    def test_submit_feedback(self, client):
        """Test valid feedback submission."""
        response = client.post(
            "/api/v1/feedback",
            data=json.dumps({
                "request_id": "req-12345678",
                "correct_intent": "billing_inquiry",
                "agent_id": "agent-001",
            }),
            content_type="application/json",
        )
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data["status"] == "feedback_recorded"

    def test_feedback_missing_fields(self, client):
        """Test feedback with missing required fields."""
        response = client.post(
            "/api/v1/feedback",
            data=json.dumps({"request_id": "req-12345678"}),
            content_type="application/json",
        )
        assert response.status_code == 400


class TestHealthEndpoint:
    """Test GET /api/v1/health."""

    def test_health_check(self, client):
        """Test health endpoint returns status."""
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        data = json.loads(response.data)
        assert "status" in data
        assert "components" in data

    def test_health_includes_components(self, client):
        """Test health check includes all components."""
        response = client.get("/api/v1/health")
        data = json.loads(response.data)
        components = data["components"]
        assert "model" in components
        assert "cache" in components


class TestMetricsEndpoint:
    """Test GET /api/v1/metrics."""

    def test_metrics(self, client):
        """Test metrics endpoint returns stats."""
        response = client.get("/api/v1/metrics")
        assert response.status_code == 200
        data = json.loads(response.data)
        assert "service" in data