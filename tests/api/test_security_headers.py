
from types import SimpleNamespace

from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError

import bamo.main as main

from bamo.caching.rate_limiter import RateLimiter


EXPECTED_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Content-Security-Policy": (
        "default-src 'none'; frame-ancestors 'none'"
    ),
    "Cache-Control": "no-store",
}


def assert_security_headers(response):
    for name, expected_value in EXPECTED_SECURITY_HEADERS.items():
        assert response.headers.get(name) == expected_value


class FailingRedis:
    """Simulate a Redis connection failure."""

    def eval(self, *args, **kwargs):
        raise RedisConnectionError("Redis unavailable")


def test_health_response_contains_security_headers():
    with TestClient(main.app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert_security_headers(response)


def test_api_authentication_error_contains_security_headers():
    with TestClient(main.app) as client:
        response = client.get("/api/v1/auth/me")

    assert response.status_code == 401
    assert_security_headers(response)


def test_rate_limit_response_contains_security_headers(
    monkeypatch,
):
    class RejectingRateLimiter:
        def check(self, **kwargs):
            return SimpleNamespace(
                allowed=False,
                retry_after=30,
                limit=1,
            )

    with TestClient(main.app) as client:
        client.app.state.settings = SimpleNamespace(
            app_env="development",
            allowed_hosts=("testserver",),
            rate_limit_enabled=True,
            rate_limit_ip_requests=1,
            rate_limit_window_seconds=60,
        )

        client.app.state.rate_limiter = RejectingRateLimiter()

        response = client.get("/api/v1/auth/me")

    assert response.status_code == 429
    assert_security_headers(response)


def test_production_redis_failure_returns_503_with_security_headers():
    with TestClient(main.app) as client:
        client.app.state.settings = SimpleNamespace(
            app_env="production",
            allowed_hosts=("testserver",),
            rate_limit_enabled=True,
            rate_limit_ip_requests=100,
            rate_limit_window_seconds=60,
        )

        client.app.state.rate_limiter = RateLimiter(
            FailingRedis(),
            fail_closed=True,
        )

        response = client.get("/api/v1/auth/me")

    assert response.status_code == 503

    assert response.json() == {
        "detail": "Rate limiting is temporarily unavailable."
    }

    assert_security_headers(response)


