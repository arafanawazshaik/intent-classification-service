"""
PostgreSQL Client for Configuration and Routing Rules.
Stores intent-to-department mappings and confidence thresholds.
Falls back to hardcoded defaults when PostgreSQL is unavailable.
"""

from configs.logging_config import get_logger

logger = get_logger(__name__)

# Hardcoded fallback routing configuration
# Used when PostgreSQL is unavailable
DEFAULT_ROUTING_CONFIG = {
    "billing_inquiry": {
        "department": "Billing Department",
        "queue": "billing_queue",
        "priority": 2,
    },
    "technical_support": {
        "department": "Technical Support - Level 1",
        "queue": "tech_support_l1",
        "priority": 2,
    },
    "plan_change": {
        "department": "Sales & Retention",
        "queue": "sales_queue",
        "priority": 3,
    },
    "cancellation": {
        "department": "Retention Team",
        "queue": "retention_queue",
        "priority": 1,
    },
    "new_service": {
        "department": "New Accounts",
        "queue": "new_accounts_queue",
        "priority": 3,
    },
    "network_issue": {
        "department": "Network Operations",
        "queue": "network_ops_queue",
        "priority": 1,
    },
    "device_support": {
        "department": "Device Support",
        "queue": "device_support_queue",
        "priority": 3,
    },
    "general_inquiry": {
        "department": "General Support",
        "queue": "general_queue",
        "priority": 4,
    },
    "complaint": {
        "department": "Customer Relations",
        "queue": "complaints_queue",
        "priority": 1,
    },
}

# Default confidence thresholds per intent
DEFAULT_THRESHOLDS = {
    "billing_inquiry": 0.60,
    "technical_support": 0.60,
    "plan_change": 0.55,
    "cancellation": 0.75,      # High — misrouting to retention is costly
    "new_service": 0.55,
    "network_issue": 0.60,
    "device_support": 0.55,
    "general_inquiry": 0.50,   # Low — safe to route anywhere
    "complaint": 0.70,         # High — needs careful handling
}


class PostgresClient:
    """
    PostgreSQL client for routing configuration and service settings.

    Tables:
        intent_routing: Maps intents to departments and queues
        confidence_thresholds: Per-intent confidence thresholds
        service_config: Key-value service configuration
    """

    def __init__(self, host="localhost", port=5432, dbname="intent_config",
                 user="intent_service", password="intent_pass_2019"):
        """
        Initialize PostgreSQL connection.

        Args:
            host: PostgreSQL server hostname.
            port: PostgreSQL server port.
            dbname: Database name.
            user: Database user.
            password: Database password.
        """
        self.connected = False
        self.conn = None

        # Cache routing config in memory (refreshed periodically)
        self._routing_cache = dict(DEFAULT_ROUTING_CONFIG)
        self._threshold_cache = dict(DEFAULT_THRESHOLDS)

        try:
            import psycopg2

            self.conn = psycopg2.connect(
                host=host,
                port=port,
                dbname=dbname,
                user=user,
                password=password,
                connect_timeout=5,
            )
            self.conn.autocommit = True
            self.connected = True
            logger.info(f"PostgreSQL connected at {host}:{port}/{dbname}")

            # Load config into memory cache
            self._refresh_routing_cache()
            self._refresh_threshold_cache()

        except Exception as e:
            logger.warning(
                f"PostgreSQL unavailable ({e}), using default routing config"
            )
            self.connected = False

    def get_routing(self, intent):
        """
        Get routing destination for an intent.

        Args:
            intent: Predicted intent label.

        Returns:
            dict: {department, queue, priority} for the intent.
        """
        if intent in self._routing_cache:
            return self._routing_cache[intent]

        # Unknown intent, route to general
        return DEFAULT_ROUTING_CONFIG["general_inquiry"]

    def get_confidence_threshold(self, intent):
        """
        Get confidence threshold for a specific intent.

        Args:
            intent: Intent label to look up.

        Returns:
            float: Confidence threshold for the intent.
        """
        return self._threshold_cache.get(intent, 0.65)

    def get_all_routing(self):
        """Get all routing rules."""
        return dict(self._routing_cache)

    def get_service_config(self, key, default=None):
        """
        Get a service configuration value.

        Args:
            key: Configuration key.
            default: Default value if key not found.

        Returns:
            Configuration value or default.
        """
        if not self.connected:
            return default

        try:
            cur = self.conn.cursor()
            cur.execute(
                "SELECT config_value FROM service_config WHERE config_key = %s",
                (key,),
            )
            row = cur.fetchone()
            cur.close()
            return row[0] if row else default
        except Exception as e:
            logger.error(f"Failed to get config '{key}': {e}")
            return default

    def _refresh_routing_cache(self):
        """Load routing rules from PostgreSQL into memory."""
        if not self.connected:
            return

        try:
            cur = self.conn.cursor()
            cur.execute(
                "SELECT intent_label, department, queue_name, priority "
                "FROM intent_routing WHERE is_active = TRUE"
            )
            rows = cur.fetchall()
            cur.close()

            if rows:
                for row in rows:
                    self._routing_cache[row[0]] = {
                        "department": row[1],
                        "queue": row[2],
                        "priority": row[3],
                    }
                logger.info(f"Loaded {len(rows)} routing rules from PostgreSQL")
            else:
                logger.warning("No routing rules found in PostgreSQL, using defaults")

        except Exception as e:
            logger.error(f"Failed to refresh routing cache: {e}")

    def _refresh_threshold_cache(self):
        """Load confidence thresholds from PostgreSQL into memory."""
        if not self.connected:
            return

        try:
            cur = self.conn.cursor()
            cur.execute(
                "SELECT intent_label, threshold FROM confidence_thresholds "
                "WHERE is_active = TRUE"
            )
            rows = cur.fetchall()
            cur.close()

            if rows:
                for row in rows:
                    self._threshold_cache[row[0]] = float(row[1])
                logger.info(f"Loaded {len(rows)} confidence thresholds from PostgreSQL")
            else:
                logger.warning("No thresholds found in PostgreSQL, using defaults")

        except Exception as e:
            logger.error(f"Failed to refresh threshold cache: {e}")

    def get_status(self):
        """Check PostgreSQL connection status."""
        if self.connected:
            try:
                cur = self.conn.cursor()
                cur.execute("SELECT 1")
                cur.close()
                return {"status": "connected"}
            except Exception:
                self.connected = False
                return {"status": "disconnected"}
        return {"status": "disconnected"}