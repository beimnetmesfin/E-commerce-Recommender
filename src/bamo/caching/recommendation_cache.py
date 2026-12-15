import hashlib
import json
import logging
import re
from time import perf_counter
from typing import Any, TypeVar
from uuid import UUID

from pydantic import BaseModel, ValidationError
from redis.exceptions import RedisError

from bamo.caching.metrics import CacheMetrics


logger = logging.getLogger(__name__)

ResponseModel = TypeVar("ResponseModel", bound=BaseModel)


class RecommendationCache:
    """
    Redis-backed cache for validated recommendation responses.

    PostgreSQL remains the source of truth for cache generations.
    Redis failures are treated as cache misses and never prevent
    recommendation generation.
    """

    KEY_PREFIX = "bamo:recommendations:v2"
    NAMESPACE_PATTERN = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")

    def __init__(
        self,
        redis_client: Any | None,
        ttl_seconds: int = 300,
        metrics: CacheMetrics | None = None,
    ) -> None:
        if (
            isinstance(ttl_seconds, bool)
            or not isinstance(ttl_seconds, int)
            or ttl_seconds <= 0
        ):
            raise ValueError("ttl_seconds must be a positive integer.")

        self._redis = redis_client
        self._ttl_seconds = ttl_seconds
        self._metrics = metrics

    @property
    def enabled(self) -> bool:
        return self._redis is not None

    @staticmethod
    def _normalize_request(request: BaseModel) -> dict[str, Any]:
        if not isinstance(request, BaseModel):
            raise TypeError("request must be a Pydantic model.")

        return request.model_dump(
            mode="json",
            exclude_unset=False,
            exclude_defaults=False,
            exclude_none=False,
        )

    @classmethod
    def _validate_namespace(cls, namespace: str) -> None:
        if (
            not isinstance(namespace, str)
            or cls.NAMESPACE_PATTERN.fullmatch(namespace) is None
        ):
            raise ValueError(
                "namespace must start with a lowercase letter and "
                "contain only lowercase letters, numbers, underscores, "
                "or hyphens, with a maximum length of 64 characters."
            )

    @classmethod
    def build_key(
        cls,
        tenant_id: UUID,
        generation: int,
        namespace: str,
        request: BaseModel,
    ) -> str:
        """Build a deterministic tenant-, generation-, and endpoint-scoped key."""

        if not isinstance(tenant_id, UUID):
            raise TypeError("tenant_id must be a UUID.")

        if (
            isinstance(generation, bool)
            or not isinstance(generation, int)
            or generation < 0
        ):
            raise ValueError("generation must be a non-negative integer.")

        cls._validate_namespace(namespace)
        normalized_request = cls._normalize_request(request)

        canonical_request = json.dumps(
            normalized_request,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )

        request_hash = hashlib.sha256(
            canonical_request.encode("utf-8")
        ).hexdigest()

        return (
            f"{cls.KEY_PREFIX}:"
            f"{tenant_id}:"
            f"{generation}:"
            f"{namespace}:"
            f"{request_hash}"
        )

    def get(
        self,
        tenant_id: UUID,
        generation: int,
        namespace: str,
        request: BaseModel,
        response_model: type[ResponseModel],
    ) -> ResponseModel | None:
        """
        Retrieve and validate a cached response.

        Returns None for cache misses, unavailable Redis, invalid
        payloads, or Redis errors.
        """

        if self._redis is None:
            if self._metrics is not None:
                self._metrics.record_bypass()
            return None

        key = self.build_key(
            tenant_id=tenant_id,
            generation=generation,
            namespace=namespace,
            request=request,
        )

        started_at = perf_counter()

        try:
            cached_value = self._redis.get(key)
        except RedisError as exc:
            if self._metrics is not None:
                self._metrics.record_read(
                    perf_counter() - started_at,
                    "error",
                )

            logger.warning(
                "Recommendation cache read failed. Error type: %s",
                type(exc).__name__,
            )
            return None

        if cached_value is None:
            if self._metrics is not None:
                self._metrics.record_read(
                    perf_counter() - started_at,
                    "miss",
                )
            return None

        try:
            if isinstance(cached_value, bytes):
                cached_value = cached_value.decode("utf-8")

            if not isinstance(cached_value, str):
                raise ValueError("Cached response must be JSON text.")

            payload = json.loads(cached_value)

            if not isinstance(payload, dict):
                raise ValueError("Cached response must be a JSON object.")

            validated_response = response_model.model_validate(payload)

        except (
            UnicodeDecodeError,
            json.JSONDecodeError,
            ValidationError,
            TypeError,
            ValueError,
        ) as exc:
            if self._metrics is not None:
                self._metrics.record_read(
                    perf_counter() - started_at,
                    "invalid",
                )

            logger.warning(
                "Invalid recommendation cache entry. Error type: %s",
                type(exc).__name__,
            )
            return None

        if self._metrics is not None:
            self._metrics.record_read(
                perf_counter() - started_at,
                "hit",
            )

        return validated_response

    def set(
        self,
        tenant_id: UUID,
        generation: int,
        namespace: str,
        request: BaseModel,
        response: BaseModel,
    ) -> bool:
        """
        Store a Pydantic response as JSON with the configured TTL.

        Returns False when Redis is unavailable or a Redis write fails.
        """

        if self._redis is None:
            return False

        if not isinstance(response, BaseModel):
            raise TypeError("response must be a Pydantic model.")

        key = self.build_key(
            tenant_id=tenant_id,
            generation=generation,
            namespace=namespace,
            request=request,
        )

        payload = json.dumps(
            response.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )

        started_at = perf_counter()

        try:
            self._redis.set(
                key,
                payload,
                ex=self._ttl_seconds,
            )

            if self._metrics is not None:
                self._metrics.record_write(
                    perf_counter() - started_at,
                    success=True,
                )

            return True

        except RedisError as exc:
            if self._metrics is not None:
                self._metrics.record_write(
                    perf_counter() - started_at,
                    success=False,
                )

            logger.warning(
                "Recommendation cache write failed. Error type: %s",
                type(exc).__name__,
            )
            return False
