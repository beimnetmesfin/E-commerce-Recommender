
import hashlib
import logging
from dataclasses import dataclass

from redis.exceptions import RedisError

from bamo.ml.workers.safe_logging import log_safe_exception


logger = logging.getLogger(__name__)


_RATE_LIMIT_SCRIPT = """
local current = redis.call("INCR", KEYS[1])

if current == 1 then
    redis.call("EXPIRE", KEYS[1], ARGV[1])
end

local ttl = redis.call("TTL", KEYS[1])

if ttl < 0 then
    redis.call("EXPIRE", KEYS[1], ARGV[1])
    ttl = tonumber(ARGV[1])
end

return {current, ttl}
"""


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    limit: int
    remaining: int
    retry_after: int


class RateLimiterUnavailable(Exception):
    """Raised when rate limiting cannot operate safely."""


class RateLimiter:
    """
    Redis-backed distributed fixed-window rate limiter.

    Redis Lua ensures that incrementing the counter and assigning
    its expiration are atomic across API workers.
    """

    KEY_PREFIX = "bamo:rate-limit:v1"

    def __init__(
        self,
        redis_client,
        *,
        fail_closed: bool,
    ) -> None:
        self._redis = redis_client
        self._fail_closed = fail_closed

    @staticmethod
    def _identity_digest(identity: str) -> str:
        return hashlib.sha256(
            identity.encode("utf-8")
        ).hexdigest()

    def _key(self, scope: str, identity: str) -> str:
        digest = self._identity_digest(identity)

        return f"{self.KEY_PREFIX}:{scope}:{digest}"

    @staticmethod
    def _parse_redis_result(result) -> tuple[int, int]:
        """
        Validate the Redis Lua response.

        The script must return exactly two non-boolean integers:
        the request counter and the remaining window TTL.
        """

        if not isinstance(result, (list, tuple)):
            raise ValueError(
                "Invalid Redis rate-limit response."
            )

        if len(result) != 2:
            raise ValueError(
                "Invalid Redis rate-limit response."
            )

        current, ttl = result

        if (
            not isinstance(current, int)
            or isinstance(current, bool)
            or not isinstance(ttl, int)
            or isinstance(ttl, bool)
        ):
            raise ValueError(
                "Invalid Redis rate-limit response."
            )

        if current < 1 or ttl < 0:
            raise ValueError(
                "Invalid Redis rate-limit response."
            )

        return current, ttl

    def check(
        self,
        *,
        scope: str,
        identity: str,
        limit: int,
        window_seconds: int,
    ) -> RateLimitResult:
        """
        Check and consume one request from a rate-limit window.

        When Redis fails or returns an invalid response, production
        rejects the request. Development can continue without limiting.
        """

        if not scope or not identity:
            raise ValueError(
                "Rate-limit scope and identity must not be empty."
            )

        if limit <= 0 or window_seconds <= 0:
            raise ValueError(
                "Rate limit and window must be greater than zero."
            )

        try:
            result = self._redis.eval(
                _RATE_LIMIT_SCRIPT,
                1,
                self._key(scope, identity),
                window_seconds,
            )

            current, ttl = self._parse_redis_result(result)

            return RateLimitResult(
                allowed=current <= limit,
                limit=limit,
                remaining=max(0, limit - current),
                retry_after=max(1, ttl),
            )

        except (
            RedisError,
            OSError,
            TimeoutError,
            TypeError,
            ValueError,
            OverflowError,
        ) as error:
            log_safe_exception(
                logger,
                logging.ERROR,
                "Redis rate limiting failed for scope '%s'.",
                scope,
                error=error,
            )

            if self._fail_closed:
                raise RateLimiterUnavailable(
                    "Distributed rate limiting is unavailable."
                ) from None

            return RateLimitResult(
                allowed=True,
                limit=limit,
                remaining=limit,
                retry_after=0,
            )
