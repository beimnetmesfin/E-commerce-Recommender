
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

import bamo.main as main


class FakeRedisConnectionManager:
    instances = []
    should_connect = True

    def __init__(self, settings):
        self.settings = settings
        self.available = False
        self.client = None
        self.connect_calls = 0
        self.close_calls = 0

        self.__class__.instances.append(self)

    def connect(self):
        self.connect_calls += 1

        if self.should_connect:
            self.available = True
            self.client = object()
            return True

        self.available = False
        self.client = None
        return False

    def close(self):
        self.close_calls += 1
        self.available = False
        self.client = None


@pytest.fixture(autouse=True)
def reset_fake_manager(monkeypatch):
    FakeRedisConnectionManager.instances = []
    FakeRedisConnectionManager.should_connect = True

    monkeypatch.setattr(
        main,
        "RedisConnectionManager",
        FakeRedisConnectionManager,
    )

    monkeypatch.setattr(
        main,
        "dispose_database_engine",
        MagicMock(),
    )


    monkeypatch.setattr(
        main,
        "verify_database_connection",
        MagicMock(),
        raising=False,
    )

    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: SimpleNamespace(
            redis_enabled=True,
            app_env="development",
            allowed_hosts=("testserver",),
            rate_limit_enabled=False,
            rate_limit_ip_requests=120,
            rate_limit_tenant_requests=300,
            rate_limit_admin_requests=30,
            rate_limit_window_seconds=60,
        ),
    )


def test_application_connects_to_redis_during_startup():
    with TestClient(main.app) as client:
        manager = main.app.state.redis_manager

        assert manager.connect_calls == 1
        assert manager.available is True
        assert main.app.state.redis_client is manager.client

        response = client.get("/health")

        assert response.status_code == 200
        assert response.json() == {
            "status": "healthy",
            "service": "BAMO API",
            "version": "0.1.0",
        }

    assert manager.close_calls == 1
    assert main.dispose_database_engine.call_count == 1
    assert main.app.state.redis_client is None
    assert main.app.state.rate_limiter is None


def test_application_starts_when_redis_is_unavailable():
    FakeRedisConnectionManager.should_connect = False

    with TestClient(main.app) as client:
        manager = main.app.state.redis_manager

        assert manager.connect_calls == 1
        assert manager.available is False
        assert main.app.state.redis_client is None

        response = client.get("/health")

        assert response.status_code == 200
        assert response.json()["status"] == "healthy"

    assert manager.close_calls == 1
    assert main.dispose_database_engine.call_count == 1


def test_redis_manager_is_created_once_per_application_lifespan():
    with TestClient(main.app):
        assert len(FakeRedisConnectionManager.instances) == 1

    assert len(FakeRedisConnectionManager.instances) == 1
    assert FakeRedisConnectionManager.instances[0].close_calls == 1
    assert main.dispose_database_engine.call_count == 1


def test_production_startup_fails_when_redis_is_unavailable(
    monkeypatch,
):
    FakeRedisConnectionManager.should_connect = False

    production_settings = SimpleNamespace(
        redis_enabled=True,
        app_env="production",
        allowed_hosts=("testserver",),
        rate_limit_enabled=True,
        rate_limit_ip_requests=120,
        rate_limit_tenant_requests=300,
        rate_limit_admin_requests=30,
        rate_limit_window_seconds=60,
    )

    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: production_settings,
    )

    with pytest.raises(
        RuntimeError,
        match="Production cannot start without Redis",
    ):
        with TestClient(main.app):
            pass

    manager = FakeRedisConnectionManager.instances[0]

    assert manager.connect_calls == 1
    assert manager.available is False
    assert manager.close_calls == 1
    assert main.dispose_database_engine.call_count == 1


def test_production_startup_rejects_missing_admin_token(
    monkeypatch,
):
    def invalid_production_settings():
        raise ValueError(
            "Production requires a configured ADMIN_API_TOKEN."
        )

    monkeypatch.setattr(
        main,
        "get_settings",
        invalid_production_settings,
    )

    with pytest.raises(
        ValueError,
        match="ADMIN_API_TOKEN",
    ):
        with TestClient(main.app):
            pass

    # Configuration validation happens before resource initialization.
    assert FakeRedisConnectionManager.instances == []
    assert main.dispose_database_engine.call_count == 0


def test_valid_production_settings_reach_redis_initialization(
    monkeypatch,
):
    production_settings = SimpleNamespace(
        redis_enabled=True,
        app_env="production",
        allowed_hosts=("testserver",),
        rate_limit_enabled=True,
        rate_limit_ip_requests=120,
        rate_limit_tenant_requests=300,
        rate_limit_admin_requests=30,
        rate_limit_window_seconds=60,
    )

    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: production_settings,
    )

    with TestClient(main.app):
        manager = main.app.state.redis_manager

        assert manager.connect_calls == 1
        assert manager.available is True
        assert main.app.state.rate_limiter is not None

    assert manager.close_calls == 1
    assert main.dispose_database_engine.call_count == 1


def test_redis_is_closed_when_database_disposal_fails(
    monkeypatch,
):
    disposal_error = RuntimeError("Database disposal failed.")

    monkeypatch.setattr(
        main,
        "dispose_database_engine",
        MagicMock(side_effect=disposal_error),
    )

    with pytest.raises(
        RuntimeError,
        match="Database disposal failed",
    ):
        with TestClient(main.app):
            pass

    manager = FakeRedisConnectionManager.instances[0]

    assert manager.close_calls == 1
    assert manager.available is False
    assert main.app.state.redis_client is None
    assert main.app.state.rate_limiter is None
    assert main.dispose_database_engine.call_count == 1

def test_development_startup_does_not_verify_database(monkeypatch):
    database_check = MagicMock()

    monkeypatch.setattr(
        main,
        "verify_database_connection",
        database_check,
        raising=False,
    )

    with TestClient(main.app) as client:
        assert client.get("/health").status_code == 200

    database_check.assert_not_called()


def test_test_environment_startup_does_not_verify_database(monkeypatch):
    database_check = MagicMock()

    monkeypatch.setattr(
        main,
        "verify_database_connection",
        database_check,
        raising=False,
    )

    test_settings = SimpleNamespace(
        redis_enabled=False,
        app_env="test",
        allowed_hosts=("testserver",),
        rate_limit_enabled=False,
        rate_limit_ip_requests=120,
        rate_limit_tenant_requests=300,
        rate_limit_admin_requests=30,
        rate_limit_window_seconds=60,
    )

    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: test_settings,
    )

    with TestClient(main.app) as client:
        assert client.get("/health").status_code == 200

    database_check.assert_not_called()


def test_production_startup_verifies_database_before_serving(
    monkeypatch,
):
    database_check = MagicMock()

    monkeypatch.setattr(
        main,
        "verify_database_connection",
        database_check,
        raising=False,
    )

    production_settings = SimpleNamespace(
        redis_enabled=True,
        app_env="production",
        allowed_hosts=("testserver",),
        rate_limit_enabled=True,
        rate_limit_ip_requests=120,
        rate_limit_tenant_requests=300,
        rate_limit_admin_requests=30,
        rate_limit_window_seconds=60,
    )

    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: production_settings,
    )

    with TestClient(main.app) as client:
        database_check.assert_called_once_with()

        response = client.get("/health")
        assert response.status_code == 200

    manager = FakeRedisConnectionManager.instances[0]

    assert manager.connect_calls == 1
    assert manager.close_calls == 1
    assert main.dispose_database_engine.call_count == 1


def test_production_database_failure_aborts_startup_and_cleans_up(
    monkeypatch,
):
    database_check = MagicMock(
        side_effect=RuntimeError(
            "Database connectivity check failed."
        )
    )

    monkeypatch.setattr(
        main,
        "verify_database_connection",
        database_check,
        raising=False,
    )

    production_settings = SimpleNamespace(
        redis_enabled=True,
        app_env="production",
        allowed_hosts=("testserver",),
        rate_limit_enabled=True,
        rate_limit_ip_requests=120,
        rate_limit_tenant_requests=300,
        rate_limit_admin_requests=30,
        rate_limit_window_seconds=60,
    )

    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: production_settings,
    )

    with pytest.raises(
        RuntimeError,
        match="Database connectivity check failed",
    ):
        with TestClient(main.app):
            pass

    database_check.assert_called_once_with()

    manager = FakeRedisConnectionManager.instances[0]

    assert manager.close_calls == 1
    assert manager.available is False
    assert main.app.state.redis_client is None
    assert main.app.state.rate_limiter is None
    assert main.dispose_database_engine.call_count == 1
