from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

import bamo.main as main
from bamo.config import get_settings


@pytest.mark.parametrize(
    "host",
    [
        "localhost",
        "127.0.0.1",
        "testserver",
    ],
)
def test_development_accepts_local_hosts(host):
    with TestClient(main.app) as client:
        response = client.get(
            "/health",
            headers={"Host": host},
        )

    assert response.status_code == 200


def test_development_accepts_other_hosts_when_allowlist_is_unset(
    monkeypatch,
):
    monkeypatch.delenv("BAMO_ALLOWED_HOSTS", raising=False)
    monkeypatch.setenv("APP_ENV", "development")

    with TestClient(main.app) as client:
        response = client.get(
            "/health",
            headers={"Host": "attacker.invalid"},
        )

    assert response.status_code == 200


@pytest.mark.parametrize(
    "host",
    [
        "attacker.invalid",
        "localhost.evil.invalid",
        "",
    ],
)
def test_production_rejects_untrusted_hosts(host):
    with TestClient(main.app) as client:
        client.app.state.settings = replace(
            client.app.state.settings,
            app_env="production",
            allowed_hosts=("api.example.com",),
        )

        response = client.get(
            "/health",
            headers={"Host": host},
        )

    assert response.status_code == 400


def test_production_accepts_configured_host():
    with TestClient(main.app) as client:
        client.app.state.settings = replace(
            client.app.state.settings,
            app_env="production",
            allowed_hosts=("api.example.com",),
        )

        response = client.get(
            "/health",
            headers={"Host": "api.example.com"},
        )

    assert response.status_code == 200


def test_production_host_matching_is_case_insensitive():
    with TestClient(main.app) as client:
        client.app.state.settings = replace(
            client.app.state.settings,
            app_env="production",
            allowed_hosts=("api.example.com",),
        )

        response = client.get(
            "/health",
            headers={"Host": "API.EXAMPLE.COM"},
        )

    assert response.status_code == 200


@pytest.mark.parametrize(
    "host",
    [
        "shop.example.com",
        "store.shop.example.com",
    ],
)
def test_production_accepts_configured_subdomains(host):
    with TestClient(main.app) as client:
        client.app.state.settings = replace(
            client.app.state.settings,
            app_env="production",
            allowed_hosts=("*.example.com",),
        )

        response = client.get(
            "/health",
            headers={"Host": host},
        )

    assert response.status_code == 200


def test_production_rejects_root_domain_for_subdomain_wildcard():
    with TestClient(main.app) as client:
        client.app.state.settings = replace(
            client.app.state.settings,
            app_env="production",
            allowed_hosts=("*.example.com",),
        )

        response = client.get(
            "/health",
            headers={"Host": "example.com"},
        )

    assert response.status_code == 400


def test_production_fails_closed_when_allowlist_is_missing():
    with TestClient(main.app) as client:
        client.app.state.settings = replace(
            client.app.state.settings,
            app_env="production",
            allowed_hosts=(),
        )

        response = client.get("/health")

    assert response.status_code == 400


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
        "bamo-production-admin-token-7f9a2c4e6b8d1f3a",
    )


def test_production_requires_allowed_hosts(monkeypatch):
    configure_valid_production(monkeypatch)
    monkeypatch.delenv("BAMO_ALLOWED_HOSTS")

    with pytest.raises(ValueError, match="BAMO_ALLOWED_HOSTS"):
        get_settings()


@pytest.mark.parametrize(
    "value",
    [
        "*",
        "api.example.com,*",
        "https://api.example.com",
        "api.example.com/path",
        "api.example.com:8000",
        "*.example.com,",
        "api..example.com",
        "api example.com",
        "api.example.com, ,other.example.com",
        "api.*.example.com",
    ],
)
def test_production_rejects_invalid_host_allowlists(
    monkeypatch,
    value,
):
    configure_valid_production(monkeypatch)
    monkeypatch.setenv("BAMO_ALLOWED_HOSTS", value)

    with pytest.raises(ValueError, match="BAMO_ALLOWED_HOSTS"):
        get_settings()


def test_production_accepts_explicit_host_allowlist(monkeypatch):
    configure_valid_production(monkeypatch)
    monkeypatch.setenv(
        "BAMO_ALLOWED_HOSTS",
        "api.example.com,admin.example.com",
    )

    settings = get_settings()

    assert settings.allowed_hosts == (
        "api.example.com",
        "admin.example.com",
    )


def test_nonproduction_defaults_to_wildcard_when_unset(monkeypatch):
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.delenv("BAMO_ALLOWED_HOSTS", raising=False)

    settings = get_settings()

    assert settings.allowed_hosts == ("*",)


def test_allowed_hosts_are_normalized(monkeypatch):
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv(
        "BAMO_ALLOWED_HOSTS",
        " LOCALHOST , API.EXAMPLE.COM. ",
    )

    settings = get_settings()

    assert settings.allowed_hosts == (
        "localhost",
        "api.example.com",
    )


def test_production_host_rejection_contains_security_headers():
    with TestClient(main.app) as client:
        client.app.state.settings = replace(
            client.app.state.settings,
            app_env="production",
            allowed_hosts=("api.example.com",),
        )

        response = client.get(
            "/health",
            headers={"Host": "attacker.invalid"},
        )

    assert response.status_code == 400

    expected_headers = {
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "strict-origin-when-cross-origin",
        "Content-Security-Policy": (
            "default-src 'none'; frame-ancestors 'none'"
        ),
        "Cache-Control": "no-store",
    }

    for header, expected_value in expected_headers.items():
        assert response.headers.get(header) == expected_value
