"""
MongoDB Client for Prediction Logging and Feedback Storage.
Logs every prediction for monitoring, debugging, and retraining.
Falls back to in-memory storage when MongoDB is unavailable.
"""

import datetime
from configs.logging_config import get_logger

logger = get_logger(__name__)


class MongoClient:
    """
    MongoDB client for storing prediction logs and agent feedback.

    Collections:
        predictions: Every prediction result (for monitoring dashboards)
        feedback: Agent corrections on misrouted calls (for retraining)
    """

    def __init__(self, uri="mongodb://localhost:27017", db_name="intent_predictions"):
        """
        Initialize MongoDB connection.

        Args:
            uri: MongoDB connection URI.
            db_name: Database name for prediction data.
        """
        self.uri = uri
        self.db_name = db_name
        self.connected = False
        self.db = None

        # In-memory fallback when MongoDB is unavailable
        self._memory_predictions = []
        self._memory_feedback = []

        try:
            import pymongo

            self.client = pymongo.MongoClient(
                uri,
                serverSelectionTimeoutMS=3000,
                connectTimeoutMS=3000,
                socketTimeoutMS=5000,
            )
            # Test connection
            self.client.admin.command("ping")
            self.db = self.client[db_name]

            # Create indexes for common queries
            self.db.predictions.create_index(
                [("timestamp", pymongo.DESCENDING)],
                background=True,
            )
            self.db.predictions.create_index(
                [("intent", pymongo.ASCENDING)],
                background=True,
            )
            self.db.predictions.create_index(
                [("request_id", pymongo.ASCENDING)],
                unique=True,
                background=True,
            )
            self.db.feedback.create_index(
                [("request_id", pymongo.ASCENDING)],
                background=True,
            )

            self.connected = True
            logger.info(f"MongoDB connected at {uri}, database: {db_name}")

        except Exception as e:
            logger.warning(f"MongoDB unavailable ({e}), using in-memory fallback")
            self.connected = False

    def log_prediction(self, prediction_record):
        """
        Log a prediction result.

        Args:
            prediction_record: Dict containing:
                - request_id: Unique request identifier
                - input_text: Original customer query
                - preprocessed_text: Cleaned text
                - intent: Predicted intent label
                - confidence: Prediction confidence
                - route_to: Routing destination
                - model_version: Model that made the prediction
                - response_time_ms: Total response time
                - cached: Whether result came from cache
        """
        record = {
            **prediction_record,
            "timestamp": datetime.datetime.utcnow(),
        }

        if self.connected:
            try:
                self.db.predictions.insert_one(record)
                logger.debug(f"Logged prediction {record.get('request_id', 'unknown')}")
            except Exception as e:
                logger.error(f"Failed to log prediction to MongoDB: {e}")
                self._memory_predictions.append(record)
        else:
            self._memory_predictions.append(record)

    def log_feedback(self, feedback_record):
        """
        Log agent feedback on a prediction.

        Args:
            feedback_record: Dict containing:
                - request_id: Original prediction request ID
                - correct_intent: What the intent should have been
                - agent_id: ID of the agent providing feedback
                - notes: Optional notes from the agent
        """
        record = {
            **feedback_record,
            "timestamp": datetime.datetime.utcnow(),
        }

        if self.connected:
            try:
                self.db.feedback.insert_one(record)
                logger.info(
                    f"Feedback logged for request {record.get('request_id', 'unknown')}"
                )
            except Exception as e:
                logger.error(f"Failed to log feedback to MongoDB: {e}")
                self._memory_feedback.append(record)
        else:
            self._memory_feedback.append(record)

    def get_recent_predictions(self, limit=100):
        """Retrieve recent predictions for monitoring."""
        if self.connected:
            try:
                cursor = (
                    self.db.predictions.find(
                        {},
                        {"_id": 0},
                    )
                    .sort("timestamp", -1)
                    .limit(limit)
                )
                return list(cursor)
            except Exception as e:
                logger.error(f"Failed to query predictions: {e}")
                return self._memory_predictions[-limit:]
        return self._memory_predictions[-limit:]

    def get_feedback_stats(self):
        """Get aggregated feedback statistics for monitoring."""
        if self.connected:
            try:
                pipeline = [
                    {
                        "$group": {
                            "_id": "$correct_intent",
                            "count": {"$sum": 1},
                        }
                    },
                    {"$sort": {"count": -1}},
                ]
                results = list(self.db.feedback.aggregate(pipeline))
                return {
                    "total_feedback": sum(r["count"] for r in results),
                    "by_intent": {r["_id"]: r["count"] for r in results},
                }
            except Exception as e:
                logger.error(f"Failed to aggregate feedback: {e}")
                return {"total_feedback": len(self._memory_feedback), "by_intent": {}}
        return {"total_feedback": len(self._memory_feedback), "by_intent": {}}

    def get_status(self):
        """Check MongoDB connection status."""
        if self.connected:
            try:
                self.client.admin.command("ping")
                return {"status": "connected", "database": self.db_name}
            except Exception:
                self.connected = False
                return {"status": "disconnected", "database": self.db_name}
        return {"status": "disconnected", "database": self.db_name}