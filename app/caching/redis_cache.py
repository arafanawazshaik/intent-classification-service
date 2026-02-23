"""
Redis Caching Layer for Intent Predictions.
Caches model predictions keyed by normalized text hash to avoid redundant inference.
Falls back to NoOpCache when Redis is unavailable.
"""

import json
import redis
from configs.logging_config import get_logger

logger = get_logger(__name__)


class RedisCache:
    """
    Redis-backed prediction cache.

    Keys: SHA-256 hash of preprocessed text (from TextProcessor.get_cache_key)
    Values: JSON-serialized prediction results
    TTL: Configurable (default 1 hour)
    """

    def __init__(self, host="localhost", port=6379, db=0, password=None, ttl=3600):
        """
        Initialize Redis connection.

        Args:
            host: Redis server hostname.
            port: Redis server port.
            db: Redis database number.
            password: Redis password (None for no auth).
            ttl: Cache entry time-to-live in seconds.
        """
        self.ttl = ttl
        self.hits = 0
        self.misses = 0

        try:
            self.client = redis.Redis(
                host=host,
                port=port,
                db=db,
                password=password,
                decode_responses=True,
                socket_timeout=2,
                socket_connect_timeout=2,
                retry_on_timeout=True,
            )
            # Test connection
            self.client.ping()
            self.connected = True
            logger.info(f"Redis connected at {host}:{port}")
        except (redis.ConnectionError, redis.TimeoutError) as e:
            logger.warning(f"Redis unavailable ({e}), caching disabled")
            self.connected = False
            self.client = None

    def get(self, cache_key):
        """
        Retrieve cached prediction result.

        Args:
            cache_key: SHA-256 hash key from TextProcessor.

        Returns:
            dict: Cached prediction result, or None if not found.
        """
        if not self.connected:
            self.misses += 1
            return None

        try:
            cached = self.client.get(cache_key)
            if cached:
                self.hits += 1
                result = json.loads(cached)
                result["cached"] = True
                logger.debug(f"Cache HIT for {cache_key[:20]}...")
                return result
            else:
                self.misses += 1
                logger.debug(f"Cache MISS for {cache_key[:20]}...")
                return None
        except (redis.ConnectionError, redis.TimeoutError) as e:
            logger.warning(f"Redis get failed: {e}")
            self.misses += 1
            return None
        except json.JSONDecodeError as e:
            logger.error(f"Corrupt cache entry for {cache_key}: {e}")
            self.invalidate(cache_key)
            self.misses += 1
            return None

    def set(self, cache_key, prediction_result, ttl=None):
        """
        Cache a prediction result.

        Skips caching for low-confidence predictions (below 0.5) since
        these are unreliable and shouldn't be served from cache.

        Args:
            cache_key: SHA-256 hash key from TextProcessor.
            prediction_result: Dict with intent, confidence, etc.
            ttl: Optional override for TTL (seconds).
        """
        if not self.connected:
            return

        # Don't cache low-confidence predictions
        confidence = prediction_result.get("confidence", 0)
        if confidence < 0.5:
            logger.debug(
                f"Skipping cache for low-confidence prediction ({confidence:.2f})"
            )
            return

        try:
            # Remove transient fields before caching
            cache_data = {
                k: v
                for k, v in prediction_result.items()
                if k not in ("cached", "response_time_ms", "request_id")
            }

            self.client.setex(
                cache_key,
                ttl or self.ttl,
                json.dumps(cache_data),
            )
            logger.debug(f"Cached result for {cache_key[:20]}... (TTL: {ttl or self.ttl}s)")
        except (redis.ConnectionError, redis.TimeoutError) as e:
            logger.warning(f"Redis set failed: {e}")

    def invalidate(self, cache_key):
        """Remove a specific cache entry."""
        if not self.connected:
            return

        try:
            self.client.delete(cache_key)
            logger.debug(f"Invalidated cache key {cache_key[:20]}...")
        except (redis.ConnectionError, redis.TimeoutError) as e:
            logger.warning(f"Redis delete failed: {e}")

    def flush(self):
        """Clear all cached predictions. Use with caution."""
        if not self.connected:
            return

        try:
            self.client.flushdb()
            self.hits = 0
            self.misses = 0
            logger.info("Cache flushed")
        except (redis.ConnectionError, redis.TimeoutError) as e:
            logger.warning(f"Redis flush failed: {e}")

    def get_stats(self):
        """Return cache performance statistics."""
        total = self.hits + self.misses
        hit_rate = (self.hits / total * 100) if total > 0 else 0.0

        return {
            "enabled": self.connected,
            "hits": self.hits,
            "misses": self.misses,
            "total_requests": total,
            "hit_rate_percent": round(hit_rate, 2),
        }


class NoOpCache:
    """
    Fallback cache that does nothing.
    Used when Redis is unavailable or caching is disabled (e.g., testing).
    """

    def get(self, cache_key):
        return None

    def set(self, cache_key, prediction_result, ttl=None):
        pass

    def invalidate(self, cache_key):
        pass

    def flush(self):
        pass

    def get_stats(self):
        return {
            "enabled": False,
            "hits": 0,
            "misses": 0,
            "total_requests": 0,
            "hit_rate_percent": 0.0,
        }