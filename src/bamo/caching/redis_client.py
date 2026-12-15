
import logging
from collections.abc import Callable
from typing import Any

from redis import Redis
from redis.exceptions import RedisError

from bamo.config import Settings


logger = logging.getLogger(__name__)


class RedisConnectionManager:
    """
    Manages one Redis client pool per application worker.

    Redis is an optional optimization. Connection failures must never
    prevent the BAMO API from starting.
    """

    def __init__(
        self,
        settings: Settings,
        client_factory: Callable[..., Redis] | None = None,
    ) -> None:
        self._settings = settings
        self._client_factory = client_factory or Redis.from_url
        self._client: Redis | None = None
        self._available = False

    @property
    def available(self) -> bool:
        """Whether Redis is currently available."""
        return self._available

    @property
    def client(self) -> Redis | None:
        """Return the Redis client only when its connection is verified."""
        if not self._available:
            return None

        return self._client

    def connect(self) -> bool:
        """
        Initialize and verify Redis.

        Returns False when Redis is disabled, unconfigured, or unavailable.
        """
        if self._available and self._client is not None:
            return True

        if not self._settings.redis_enabled:
            logger.info("Redis caching is disabled.")
            return False

        redis_url = self._settings.redis_url

        if not redis_url:
            logger.warning(
                "Redis caching is enabled but REDIS_URL is not configured. "
                "Continuing without Redis."
            )
            return False

        try:
            client = self._client_factory(
                redis_url,
                decode_responses=True,
                socket_connect_timeout=(
                    self._settings.redis_socket_connect_timeout
                ),
                socket_timeout=self._settings.redis_socket_timeout,
                health_check_interval=(
                    self._settings.redis_health_check_interval
                ),
            )

            self._client = client

            if not client.ping():
                raise RedisError("Redis ping returned an unsuccessful response.")

            self._available = True

            logger.info("Redis connection established successfully.")

            return True

        except Exception as exc:
            logger.warning(
                "Redis connection is unavailable. "
                "BAMO will continue without caching. Error type: %s",
                type(exc).__name__,
            )

            self.close()

            return False

    def close(self) -> None:
        """Close the Redis client and release its connection pool."""
        client = self._client

        self._client = None
        self._available = False

        if client is None:
            return

        try:
            client.close()
            logger.info("Redis client closed.")

        except Exception as exc:
            logger.warning(
                "Could not close Redis client cleanly. Error type: %s",
                type(exc).__name__,
            )
