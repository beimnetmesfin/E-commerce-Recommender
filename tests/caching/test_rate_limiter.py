
import hashlib

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from bamo.caching.rate_limiter import (
    RateLimiter,
    RateLimiterUnavailable,
)
_UNSET = object()

class FakeRedis:
    def __init__(self):
        self.counters = {}
        self.expirations = {}
        self.fail = False
        self.response = _UNSET

    def eval(self, script, number_of_keys, key, window_seconds):
        if self.fail:
            raise RedisConnectionError("Redis unavailable")

        assert number_of_keys == 1

        if self.response is not _UNSET:
            return self.response

        current = self.counters.get(key, 0) + 1
        self.counters[key] = current
        self.expirations[key] = window_seconds

        return [current, window_seconds]


def test_first_request_is_allowed():
    redis = FakeRedis()
    limiter = RateLimiter(redis, fail_closed=True)

    result = limiter.check(
        scope="tenant",
        identity="tenant-a",
        limit=3,
        window_seconds=60,
    )

    assert result.allowed is True
    assert result.limit == 3
    assert result.remaining == 2


def test_request_is_rejected_after_limit():
    redis = FakeRedis()
    limiter = RateLimiter(redis, fail_closed=True)

    results = [
        limiter.check(
            scope="tenant",
            identity="tenant-a",
            limit=2,
            window_seconds=60,
        )
        for _ in range(3)
    ]

    assert results[0].allowed is True
    assert results[1].allowed is True
    assert results[2].allowed is False
    assert results[2].remaining == 0


def test_different_tenants_have_independent_limits():
    redis = FakeRedis()
    limiter = RateLimiter(redis, fail_closed=True)

    for _ in range(2):
        limiter.check(
            scope="tenant",
            identity="tenant-a",
            limit=2,
            window_seconds=60,
        )

    result = limiter.check(
        scope="tenant",
        identity="tenant-b",
        limit=2,
        window_seconds=60,
    )

    assert result.allowed is True
    assert result.remaining == 1


def test_different_scopes_have_independent_limits():
    redis = FakeRedis()
    limiter = RateLimiter(redis, fail_closed=True)

    limiter.check(
        scope="tenant",
        identity="same-identity",
        limit=1,
        window_seconds=60,
    )

    result = limiter.check(
        scope="admin",
        identity="same-identity",
        limit=1,
        window_seconds=60,
    )

    assert result.allowed is True


def test_redis_key_does_not_expose_identity():
    redis = FakeRedis()
    limiter = RateLimiter(redis, fail_closed=True)

    identity = "sensitive-tenant-identifier"

    limiter.check(
        scope="tenant",
        identity=identity,
        limit=5,
        window_seconds=60,
    )

    key = next(iter(redis.counters))

    expected_digest = hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()

    assert identity not in key
    assert expected_digest in key


def test_retry_after_is_returned():
    redis = FakeRedis()
    limiter = RateLimiter(redis, fail_closed=True)

    result = limiter.check(
        scope="tenant",
        identity="tenant-a",
        limit=1,
        window_seconds=60,
    )

    assert result.retry_after == 60


def test_production_fails_closed_when_redis_is_unavailable(caplog):
    redis = FakeRedis()
    redis.fail = True

    limiter = RateLimiter(redis, fail_closed=True)

    with pytest.raises(RateLimiterUnavailable):
        limiter.check(
            scope="tenant",
            identity="tenant-a",
            limit=5,
            window_seconds=60,
        )

    assert "Redis unavailable" not in caplog.text
    assert "Exception type:" in caplog.text
    assert "tenant" in caplog.text


def test_development_fails_open_when_redis_is_unavailable():
    redis = FakeRedis()
    redis.fail = True

    limiter = RateLimiter(redis, fail_closed=False)

    result = limiter.check(
        scope="tenant",
        identity="tenant-a",
        limit=5,
        window_seconds=60,
    )

    assert result.allowed is True
    assert result.remaining == 5


@pytest.mark.parametrize(
    "response",
    [
        None,
        [],
        [1],
        [1, 60, 100],
        [0, 60],
        [-1, 60],
        [1, -1],
        ["1", 60],
        [1, "60"],
        [True, 60],
        [1, False],
        {},
        "invalid",
    ],
)
def test_production_fails_closed_on_malformed_redis_response(
    response,
):
    redis = FakeRedis()
    redis.response = response

    limiter = RateLimiter(redis, fail_closed=True)

    with pytest.raises(RateLimiterUnavailable):
        limiter.check(
            scope="tenant",
            identity="tenant-a",
            limit=5,
            window_seconds=60,
        )


@pytest.mark.parametrize(
    "response",
    [
        [],
        [1],
        [0, 60],
        [1, -1],
        ["invalid", 60],
        [1, "invalid"],
        {},
        "invalid",
    ],
)
def test_development_fails_open_on_malformed_redis_response(
    response,
):
    redis = FakeRedis()
    redis.response = response

    limiter = RateLimiter(redis, fail_closed=False)

    result = limiter.check(
        scope="tenant",
        identity="tenant-a",
        limit=5,
        window_seconds=60,
    )

    assert result.allowed is True
    assert result.remaining == 5
    assert result.retry_after == 0


@pytest.mark.parametrize(
    ("scope", "identity", "limit", "window"),
    [
        ("", "tenant-a", 5, 60),
        ("tenant", "", 5, 60),
        ("tenant", "tenant-a", 0, 60),
        ("tenant", "tenant-a", 5, 0),
    ],
)
def test_invalid_rate_limit_arguments_are_rejected(
    scope,
    identity,
    limit,
    window,
):
    limiter = RateLimiter(FakeRedis(), fail_closed=True)

    with pytest.raises(ValueError):
        limiter.check(
            scope=scope,
            identity=identity,
            limit=limit,
            window_seconds=window,
        )
def test_production_recovers_when_redis_becomes_available():
    redis = FakeRedis()
    limiter = RateLimiter(redis, fail_closed=True)

    redis.fail = True

    with pytest.raises(RateLimiterUnavailable):
        limiter.check(
            scope="tenant",
            identity="tenant-a",
            limit=2,
            window_seconds=60,
        )

    redis.fail = False

    result = limiter.check(
        scope="tenant",
        identity="tenant-a",
        limit=2,
        window_seconds=60,
    )

    assert result.allowed is True
    assert result.remaining == 1

    second_result = limiter.check(
        scope="tenant",
        identity="tenant-a",
        limit=2,
        window_seconds=60,
    )

    assert second_result.allowed is True
    assert second_result.remaining == 0

    third_result = limiter.check(
        scope="tenant",
        identity="tenant-a",
        limit=2,
        window_seconds=60,
    )

    assert third_result.allowed is False
