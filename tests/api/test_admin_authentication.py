
import pytest

from fastapi.testclient import TestClient

from bamo.main import app


TEST_ADMIN_TOKEN = "test-admin-token-12345678901234567890"


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_valid_admin_token_is_accepted(client, monkeypatch):
    monkeypatch.setenv(
        "ADMIN_API_TOKEN",
        TEST_ADMIN_TOKEN,
    )

    response = client.get(
        "/api/v1/admin/me",
        headers={
            "Authorization": f"Bearer {TEST_ADMIN_TOKEN}"
        },
    )

    assert response.status_code == 200
    assert response.json()["authenticated"] is True
    assert response.json()["role"] == "platform_admin"


def test_missing_admin_token_is_rejected(client, monkeypatch):
    monkeypatch.setenv(
        "ADMIN_API_TOKEN",
        TEST_ADMIN_TOKEN,
    )

    response = client.get("/api/v1/admin/me")

    assert response.status_code == 401


def test_invalid_admin_token_is_rejected(client, monkeypatch):
    monkeypatch.setenv(
        "ADMIN_API_TOKEN",
        TEST_ADMIN_TOKEN,
    )

    response = client.get(
        "/api/v1/admin/me",
        headers={
            "Authorization": "Bearer wrong-token"
        },
    )

    assert response.status_code == 401


def test_tenant_api_key_cannot_authenticate_as_admin(
    client,
    monkeypatch,
):
    monkeypatch.setenv(
        "ADMIN_API_TOKEN",
        TEST_ADMIN_TOKEN,
    )

    response = client.get(
        "/api/v1/admin/me",
        headers={
            "X-API-Key": "bamo_live_example_tenant_key"
        },
    )

    assert response.status_code == 401


def test_missing_admin_configuration_fails_closed(
    client,
    monkeypatch,
):
    monkeypatch.delenv(
        "ADMIN_API_TOKEN",
        raising=False,
    )

    response = client.get(
        "/api/v1/admin/me",
        headers={
            "Authorization": f"Bearer {TEST_ADMIN_TOKEN}"
        },
    )

    assert response.status_code == 503


def test_short_admin_configuration_fails_closed(
    client,
    monkeypatch,
):
    monkeypatch.setenv(
        "ADMIN_API_TOKEN",
        "too-short",
    )

    response = client.get(
        "/api/v1/admin/me",
        headers={
            "Authorization": "Bearer too-short"
        },
    )

    assert response.status_code == 503


def test_invalid_authorization_scheme_is_rejected(
    client,
    monkeypatch,
):
    monkeypatch.setenv(
        "ADMIN_API_TOKEN",
        TEST_ADMIN_TOKEN,
    )

    response = client.get(
        "/api/v1/admin/me",
        headers={
            "Authorization": f"Basic {TEST_ADMIN_TOKEN}"
        },
    )

    assert response.status_code == 401
