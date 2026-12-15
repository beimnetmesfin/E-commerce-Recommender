
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import bamo.main as main
import bamo.dependencies as dependencies

from bamo.authentication.api_keys import create_api_key
from bamo.caching.rate_limiter import RateLimiter
from bamo.database.base import Base
from bamo.database.models.tenant import Tenant
from bamo.database.session import get_db


TEST_ADMIN_TOKEN = "test-admin-token-12345678901234567890"
_UNSET = object()


class FakeRedis:
    """In-memory Redis substitute for isolated rate-limit tests."""

    def __init__(self):
        self.counters = {}
        self.fail = False
        self.malformed_scope = None
        self.malformed_response = _UNSET

    def eval(self, script, number_of_keys, key, window_seconds):
        if self.fail:
            raise RedisConnectionError("Redis unavailable")

        assert number_of_keys == 1

        if (
            self.malformed_scope is not None
            and f":{self.malformed_scope}:" in key
            and self.malformed_response is not _UNSET
        ):
            return self.malformed_response

        current = self.counters.get(key, 0) + 1
        self.counters[key] = current

        return [current, window_seconds]


class FakeRedisConnectionManager:
    def __init__(self, settings):
        self.settings = settings
        self.client = FakeRedis()
        self.available = False

    def connect(self):
        self.available = True
        return True

    def close(self):
        self.available = False
        self.client = None


@pytest.fixture
def db_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(bind=engine)

    testing_session_local = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    with testing_session_local() as session:
        yield session

    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture
def client(db_session, monkeypatch):
    settings = SimpleNamespace(
        redis_enabled=True,
        app_env="development",
        allowed_hosts=("testserver",),
        rate_limit_enabled=True,
        rate_limit_ip_requests=100,
        rate_limit_tenant_requests=1,
        rate_limit_admin_requests=1,
        rate_limit_window_seconds=60,
    )

    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: settings,
    )

    monkeypatch.setattr(
        main,
        "RedisConnectionManager",
        FakeRedisConnectionManager,
    )

    monkeypatch.setattr(
        dependencies,
        "verify_admin_token",
        lambda token: token == TEST_ADMIN_TOKEN,
    )

    def override_get_db():
        yield db_session

    main.app.dependency_overrides[get_db] = override_get_db

    with TestClient(main.app) as test_client:
        yield test_client

    main.app.dependency_overrides.clear()


def create_tenant_api_key(db_session, slug):
    tenant = Tenant(
        name=f"Store {slug}",
        slug=slug,
    )

    db_session.add(tenant)
    db_session.flush()

    api_key_record, raw_api_key = create_api_key(
        tenant_id=tenant.id,
        name="Integration Test API Key",
    )

    db_session.add(api_key_record)
    db_session.commit()

    return tenant, raw_api_key


def configure_malformed_redis_response(
    client,
    *,
    scope,
    response=None,
):
    client.app.state.settings.app_env = "production"

    redis_client = client.app.state.redis_manager.client
    redis_client.malformed_scope = scope
    redis_client.malformed_response = response

    client.app.state.rate_limiter = RateLimiter(
        redis_client,
        fail_closed=True,
    )


def assert_rate_limit_unavailable(response):
    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Rate limiting is temporarily unavailable."
    )


def test_ip_rate_limit_returns_429_and_health_is_exempt(
    client,
):
    client.app.state.settings.rate_limit_ip_requests = 1

    first_response = client.get("/api/v1/auth/me")

    assert first_response.status_code == 401

    second_response = client.get("/api/v1/auth/me")

    assert second_response.status_code == 429
    assert second_response.json()["detail"] == (
        "Rate limit exceeded. Please retry later."
    )
    assert second_response.headers["Retry-After"] == "60"
    assert second_response.headers["X-RateLimit-Limit"] == "1"
    assert second_response.headers["X-RateLimit-Remaining"] == "0"

    health_response = client.get("/health")

    assert health_response.status_code == 200


def test_tenant_rate_limits_are_independent(
    client,
    db_session,
):
    tenant_a, key_a = create_tenant_api_key(
        db_session,
        "tenant-a",
    )

    tenant_b, key_b = create_tenant_api_key(
        db_session,
        "tenant-b",
    )

    first_a = client.get(
        "/api/v1/auth/me",
        headers={"X-API-Key": key_a},
    )

    first_b = client.get(
        "/api/v1/auth/me",
        headers={"X-API-Key": key_b},
    )

    second_a = client.get(
        "/api/v1/auth/me",
        headers={"X-API-Key": key_a},
    )

    assert first_a.status_code == 200
    assert first_b.status_code == 200
    assert second_a.status_code == 429

    assert first_a.json()["tenant_id"] == str(tenant_a.id)
    assert first_b.json()["tenant_id"] == str(tenant_b.id)


def test_different_api_keys_for_same_tenant_share_quota(
    client,
    db_session,
):
    tenant, first_key = create_tenant_api_key(
        db_session,
        "shared-tenant",
    )

    second_key_record, second_key = create_api_key(
        tenant_id=tenant.id,
        name="Second Integration API Key",
    )

    db_session.add(second_key_record)
    db_session.commit()

    first_response = client.get(
        "/api/v1/auth/me",
        headers={"X-API-Key": first_key},
    )

    second_response = client.get(
        "/api/v1/auth/me",
        headers={"X-API-Key": second_key},
    )

    assert first_response.status_code == 200
    assert second_response.status_code == 429


def test_invalid_api_key_does_not_consume_tenant_quota(
    client,
    db_session,
):
    _, valid_key = create_tenant_api_key(
        db_session,
        "valid-tenant",
    )

    invalid_response = client.get(
        "/api/v1/auth/me",
        headers={"X-API-Key": "invalid-api-key"},
    )

    valid_response = client.get(
        "/api/v1/auth/me",
        headers={"X-API-Key": valid_key},
    )

    second_valid_response = client.get(
        "/api/v1/auth/me",
        headers={"X-API-Key": valid_key},
    )

    assert invalid_response.status_code == 401
    assert valid_response.status_code == 200
    assert second_valid_response.status_code == 429


def test_admin_rate_limit_only_counts_valid_admin_requests(
    client,
):
    invalid_response = client.get(
        "/api/v1/admin/me",
        headers={"Authorization": "Bearer wrong-token"},
    )

    first_valid_response = client.get(
        "/api/v1/admin/me",
        headers={
            "Authorization": f"Bearer {TEST_ADMIN_TOKEN}"
        },
    )

    second_valid_response = client.get(
        "/api/v1/admin/me",
        headers={
            "Authorization": f"Bearer {TEST_ADMIN_TOKEN}"
        },
    )

    assert invalid_response.status_code == 401
    assert first_valid_response.status_code == 200
    assert second_valid_response.status_code == 429


def test_production_returns_503_when_redis_rate_limiting_fails(
    client,
):
    client.app.state.settings.app_env = "production"

    redis_client = client.app.state.redis_manager.client
    redis_client.fail = True

    client.app.state.rate_limiter = RateLimiter(
        redis_client,
        fail_closed=True,
    )

    response = client.get("/api/v1/auth/me")

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Rate limiting is temporarily unavailable."
    )


def test_development_fails_open_when_redis_rate_limiting_fails(
    client,
    db_session,
):
    _, valid_key = create_tenant_api_key(
        db_session,
        "development-tenant",
    )

    redis_client = client.app.state.redis_manager.client
    redis_client.fail = True

    response = client.get(
        "/api/v1/auth/me",
        headers={"X-API-Key": valid_key},
    )

    assert response.status_code == 200


def test_ip_rate_limit_cannot_be_bypassed_with_spoofed_forwarded_for(
    client,
):
    client.app.state.settings.rate_limit_ip_requests = 1

    first_response = client.get(
        "/api/v1/auth/me",
        headers={
            "X-Forwarded-For": "198.51.100.10",
        },
    )

    second_response = client.get(
        "/api/v1/auth/me",
        headers={
            "X-Forwarded-For": "203.0.113.20",
        },
    )

    assert first_response.status_code == 401
    assert second_response.status_code == 429
    assert second_response.headers["X-RateLimit-Limit"] == "1"


def test_production_ip_rate_limiting_returns_503_when_limiter_is_missing(
    client,
):
    client.app.state.settings.app_env = "production"
    client.app.state.rate_limiter = None

    response = client.get("/api/v1/auth/me")

    assert_rate_limit_unavailable(response)


def test_production_admin_rate_limiting_returns_503_when_redis_fails(
    client,
):
    client.app.state.settings.app_env = "production"

    redis_client = client.app.state.redis_manager.client
    redis_client.fail = True

    client.app.state.rate_limiter = RateLimiter(
        redis_client,
        fail_closed=True,
    )

    response = client.get(
        "/api/v1/admin/me",
        headers={
            "Authorization": f"Bearer {TEST_ADMIN_TOKEN}",
        },
    )

    assert_rate_limit_unavailable(response)


def test_production_admin_rate_limiting_returns_503_when_limiter_is_missing(
    client,
):
    client.app.state.settings.app_env = "production"
    client.app.state.rate_limiter = None

    response = client.get(
        "/api/v1/admin/me",
        headers={
            "Authorization": f"Bearer {TEST_ADMIN_TOKEN}",
        },
    )

    assert_rate_limit_unavailable(response)


def test_production_ip_rate_limiting_returns_503_for_malformed_redis_response(
    client,
):
    configure_malformed_redis_response(
        client,
        scope="ip",
        response=None,
    )

    response = client.get("/api/v1/auth/me")

    assert_rate_limit_unavailable(response)


def test_production_tenant_rate_limiting_returns_503_for_malformed_redis_response(
    client,
    db_session,
):
    _, valid_key = create_tenant_api_key(
        db_session,
        "malformed-tenant-response",
    )

    configure_malformed_redis_response(
        client,
        scope="tenant",
        response=None,
    )

    response = client.get(
        "/api/v1/auth/me",
        headers={"X-API-Key": valid_key},
    )

    assert_rate_limit_unavailable(response)


def test_production_admin_rate_limiting_returns_503_for_malformed_redis_response(
    client,
):
    configure_malformed_redis_response(
        client,
        scope="admin",
        response=None,
    )

    response = client.get(
        "/api/v1/admin/me",
        headers={
            "Authorization": f"Bearer {TEST_ADMIN_TOKEN}",
        },
    )

    assert_rate_limit_unavailable(response)
