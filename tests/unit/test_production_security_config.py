
import pytest

from bamo.config import get_settings


VALID_ADMIN_TOKEN = (
    "bamo-production-admin-token-"
    "7f9a2c4e6b8d1f3a"
)


def configure_valid_production(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("BAMO_ALLOWED_HOSTS", "api.example.com")
    monkeypatch.setenv("REDIS_ENABLED", "true")
    monkeypatch.setenv(
        "REDIS_URL",
        "rediss://redis.example.test:6379",
    )
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "true")
    monkeypatch.setenv(
        "ADMIN_API_TOKEN",
        VALID_ADMIN_TOKEN,
    )


@pytest.mark.parametrize(
    "environment",
    [
        "prod",
        "produciton",
        "staging",
        "invalid",
        "",
    ],
)
def test_unknown_app_environment_is_rejected(
    monkeypatch,
    environment,
):
    monkeypatch.setenv("APP_ENV", environment)

    with pytest.raises(ValueError, match="APP_ENV"):
        get_settings()


@pytest.mark.parametrize(
    "environment",
    [
        "development",
        "test",
        "production",
    ],
)
def test_supported_app_environments_are_accepted(
    monkeypatch,
    environment,
):
    monkeypatch.setenv("APP_ENV", environment)

    if environment == "production":
        configure_valid_production(monkeypatch)

    settings = get_settings()

    assert settings.app_env == environment


def test_production_requires_admin_token(monkeypatch):
    configure_valid_production(monkeypatch)
    monkeypatch.delenv("ADMIN_API_TOKEN")

    with pytest.raises(
        ValueError,
        match="ADMIN_API_TOKEN",
    ):
        get_settings()


@pytest.mark.parametrize(
    "token",
    [
        "",
        "too-short",
        "replace-with-your-own-secret-at-least-32-characters",
        "your-production-admin-token-123456789",
        "change-me-production-admin-token-123456",
        "production-placeholder-token-123456789",
    ],
)
def test_production_rejects_unsafe_admin_tokens(
    monkeypatch,
    token,
):
    configure_valid_production(monkeypatch)
    monkeypatch.setenv("ADMIN_API_TOKEN", token)

    with pytest.raises(ValueError, match="ADMIN_API_TOKEN"):
        get_settings()


def test_production_accepts_valid_admin_token(monkeypatch):
    configure_valid_production(monkeypatch)

    settings = get_settings()

    assert settings.app_env == "production"
    assert settings.admin_api_token == VALID_ADMIN_TOKEN
    assert settings.rate_limit_enabled is True
    assert settings.redis_enabled is True


def test_production_still_requires_redis(monkeypatch):
    configure_valid_production(monkeypatch)
    monkeypatch.setenv("REDIS_ENABLED", "false")

    with pytest.raises(ValueError, match="REDIS_ENABLED"):
        get_settings()


def test_production_still_requires_rate_limiting(monkeypatch):
    configure_valid_production(monkeypatch)
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "false")

    with pytest.raises(ValueError, match="Rate limiting"):
        get_settings()


@pytest.mark.parametrize(
    "redis_url",
    [
        "redis://redis.example.test:6379",
        "http://redis.example.test:6379",
        "rediss://",
        "rediss:///6379",
        "rediss://redis.example.test:invalid",
        "rediss://redis.example.test:70000",
    ],
)
def test_production_rejects_unsafe_redis_urls(
    monkeypatch,
    redis_url,
):
    configure_valid_production(monkeypatch)
    monkeypatch.setenv("REDIS_URL", redis_url)

    with pytest.raises(ValueError, match="REDIS_URL"):
        get_settings()


def test_production_accepts_tls_redis_url(monkeypatch):
    configure_valid_production(monkeypatch)

    settings = get_settings()

    assert settings.redis_url == "rediss://redis.example.test:6379"


def test_development_allows_local_plaintext_redis(monkeypatch):
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("REDIS_ENABLED", "true")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")

    settings = get_settings()

    assert settings.redis_enabled is True
    assert settings.redis_url == "redis://localhost:6379/0"


@pytest.mark.parametrize(
    "query",
    [
        "ssl_cert_reqs=none",
        "ssl_cert_reqs=optional",
        "ssl_cert_reqs=",
        "ssl_check_hostname=false",
        "ssl_check_hostname=0",
        "ssl_check_hostname=no",
        "ssl_check_hostname=",
    ],
)
def test_production_rejects_insecure_tls_overrides(
    monkeypatch,
    query,
):
    configure_valid_production(monkeypatch)
    monkeypatch.setenv(
        "REDIS_URL",
        f"rediss://redis.example.test:6379?{query}",
    )

    with pytest.raises(ValueError, match="REDIS_URL"):
        get_settings()


@pytest.mark.parametrize(
    "query",
    [
        "ssl_cert_reqs=required&ssl_cert_reqs=none",
        "ssl_cert_reqs=none&ssl_cert_reqs=required",
        "ssl_check_hostname=true&ssl_check_hostname=false",
        "ssl_check_hostname=false&ssl_check_hostname=true",
    ],
)
def test_production_rejects_duplicate_tls_security_parameters(
    monkeypatch,
    query,
):
    configure_valid_production(monkeypatch)
    monkeypatch.setenv(
        "REDIS_URL",
        f"rediss://redis.example.test:6379?{query}",
    )

    with pytest.raises(ValueError, match="REDIS_URL"):
        get_settings()


@pytest.mark.parametrize(
    "query",
    [
        "ssl_cert_reqs=required",
        "ssl_check_hostname=true",
        "ssl_cert_reqs=required&ssl_check_hostname=true",
    ],
)
def test_production_accepts_explicit_secure_tls_settings(
    monkeypatch,
    query,
):
    configure_valid_production(monkeypatch)

    redis_url = (
        "rediss://redis.example.test:6379?"
        f"{query}"
    )
    monkeypatch.setenv("REDIS_URL", redis_url)

    settings = get_settings()

    assert settings.redis_url == redis_url


def test_production_accepts_custom_ca_and_acl_credentials(
    monkeypatch,
):
    configure_valid_production(monkeypatch)

    redis_url = (
        "rediss://bamo-user:encoded%40password"
        "@redis.example.test:6379/0"
        "?ssl_ca_certs=C%3A%5Ccerts%5Credis-ca.pem"
        "&ssl_cert_reqs=required"
        "&ssl_check_hostname=true"
    )
    monkeypatch.setenv("REDIS_URL", redis_url)

    settings = get_settings()

    assert settings.redis_url == redis_url


def test_production_redis_validation_error_does_not_expose_credentials(
    monkeypatch,
):
    configure_valid_production(monkeypatch)

    redis_url = (
        "rediss://secret-user:secret-password"
        "@redis.example.test:6379"
        "?ssl_cert_reqs=none"
    )
    monkeypatch.setenv("REDIS_URL", redis_url)

    with pytest.raises(ValueError) as exc_info:
        get_settings()

    error_message = str(exc_info.value)

    assert "secret-user" not in error_message
    assert "secret-password" not in error_message
    assert redis_url not in error_message
