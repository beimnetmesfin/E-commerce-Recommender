
import pytest

from bamo.config import get_settings


def test_redis_defaults_are_safe(monkeypatch):
    monkeypatch.delenv("REDIS_ENABLED", raising=False)
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.delenv("REDIS_RECOMMENDATION_TTL", raising=False)

    settings = get_settings()

    assert settings.redis_enabled is False
    assert settings.redis_url is None
    assert settings.redis_recommendation_ttl == 300
    assert settings.redis_socket_connect_timeout == 2.0
    assert settings.redis_socket_timeout == 2.0
    assert settings.redis_health_check_interval == 30


def test_redis_configuration_reads_environment(monkeypatch):
    monkeypatch.setenv("REDIS_ENABLED", "true")
    monkeypatch.setenv("REDIS_URL", "rediss://example.test")
    monkeypatch.setenv("REDIS_RECOMMENDATION_TTL", "600")
    monkeypatch.setenv("REDIS_SOCKET_CONNECT_TIMEOUT", "3.5")
    monkeypatch.setenv("REDIS_SOCKET_TIMEOUT", "4.5")
    monkeypatch.setenv("REDIS_HEALTH_CHECK_INTERVAL", "45")

    settings = get_settings()

    assert settings.redis_enabled is True
    assert settings.redis_url == "rediss://example.test"
    assert settings.redis_recommendation_ttl == 600
    assert settings.redis_socket_connect_timeout == 3.5
    assert settings.redis_socket_timeout == 4.5
    assert settings.redis_health_check_interval == 45


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("true", True),
        ("TRUE", True),
        ("1", True),
        ("yes", True),
        ("on", True),
        ("false", False),
        ("FALSE", False),
        ("0", False),
        ("no", False),
        ("off", False),
    ],
)
def test_redis_enabled_accepts_valid_boolean_values(
    monkeypatch,
    value,
    expected,
):
    monkeypatch.setenv("REDIS_ENABLED", value)

    assert get_settings().redis_enabled is expected


def test_invalid_redis_enabled_value_raises(monkeypatch):
    monkeypatch.setenv("REDIS_ENABLED", "sometimes")

    with pytest.raises(ValueError, match="valid boolean"):
        get_settings()


@pytest.mark.parametrize("value", ["0", "-1", "invalid"])
def test_invalid_recommendation_ttl_raises(monkeypatch, value):
    monkeypatch.setenv("REDIS_RECOMMENDATION_TTL", value)

    with pytest.raises(ValueError):
        get_settings()


@pytest.mark.parametrize(
    "variable",
    [
        "REDIS_SOCKET_CONNECT_TIMEOUT",
        "REDIS_SOCKET_TIMEOUT",
    ],
)
@pytest.mark.parametrize("value", ["0", "-1", "invalid", "nan", "inf"])
def test_invalid_redis_timeout_raises(monkeypatch, variable, value):
    monkeypatch.setenv(variable, value)

    with pytest.raises(ValueError):
        get_settings()


def test_empty_redis_url_is_treated_as_unconfigured(monkeypatch):
    monkeypatch.setenv("REDIS_URL", "   ")

    assert get_settings().redis_url is None


def test_index_generation_cleanup_interval_defaults_to_24_hours(
    monkeypatch,
):
    monkeypatch.delenv(
        "BAMO_INDEX_CLEANUP_INTERVAL_SECONDS",
        raising=False,
    )

    assert (
        get_settings().index_generation_cleanup_interval_seconds
        == 86400
    )


def test_index_generation_cleanup_interval_reads_environment(
    monkeypatch,
):
    monkeypatch.setenv(
        "BAMO_INDEX_CLEANUP_INTERVAL_SECONDS",
        "3600",
    )

    assert (
        get_settings().index_generation_cleanup_interval_seconds
        == 3600
    )


@pytest.mark.parametrize("value", ["0", "-1", "invalid"])
def test_invalid_index_generation_cleanup_interval_raises(
    monkeypatch,
    value,
):
    monkeypatch.setenv(
        "BAMO_INDEX_CLEANUP_INTERVAL_SECONDS",
        value,
    )

    with pytest.raises(ValueError):
        get_settings()


def test_tenant_lock_timeout_defaults_to_5_seconds(monkeypatch):
    monkeypatch.delenv(
        "BAMO_INDEX_TENANT_LOCK_TIMEOUT_SECONDS",
        raising=False,
    )

    assert get_settings().index_tenant_lock_timeout_seconds == 5


def test_tenant_lock_timeout_reads_environment(monkeypatch):
    monkeypatch.setenv(
        "BAMO_INDEX_TENANT_LOCK_TIMEOUT_SECONDS",
        "8",
    )

    assert get_settings().index_tenant_lock_timeout_seconds == 8


@pytest.mark.parametrize("value", ["0", "-1", "invalid"])
def test_invalid_tenant_lock_timeout_raises(monkeypatch, value):
    monkeypatch.setenv(
        "BAMO_INDEX_TENANT_LOCK_TIMEOUT_SECONDS",
        value,
    )

    with pytest.raises(ValueError):
        get_settings()
