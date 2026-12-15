
import pytest

from fastapi.testclient import TestClient

from bamo.main import app


TEST_ADMIN_TOKEN = "test-admin-token-12345678901234567890"
TEST_TENANT_ID = "00000000-0000-0000-0000-000000000001"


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


def test_every_admin_operation_requires_authentication(client):
    """
    Verify that every documented admin HTTP operation rejects
    requests without administrator authentication.

    OpenAPI is used because included routers are not necessarily
    flattened into app.routes by the installed FastAPI version.
    """

    admin_paths = {
        path: operations
        for path, operations in app.openapi()["paths"].items()
        if path.startswith("/api/v1/admin/")
    }

    assert admin_paths, "No admin paths were discovered in OpenAPI."

    request_bodies = {
        ("post", "/api/v1/admin/tenants"): {
            "name": "Authentication Test Store",
            "slug": "authentication-test-store",
        },
        ("post", "/api/v1/admin/tenants/{tenant_id}/api-keys"): {
            "name": "Authentication Test Key",
        },
    }

    tested_operations = 0

    for path, operations in admin_paths.items():
        concrete_path = path.replace(
            "{tenant_id}",
            TEST_TENANT_ID,
        )

        for method, operation in operations.items():
            method = method.lower()

            if method not in {
                "get",
                "post",
                "put",
                "patch",
                "delete",
            }:
                continue

            payload = request_bodies.get((method, path))

            response = client.request(
                method.upper(),
                concrete_path,
                json=payload,
            )

            tested_operations += 1

            assert response.status_code == 401, (
                f"Admin operation {method.upper()} {path} "
                f"did not reject unauthenticated access. "
                f"Received HTTP {response.status_code}: "
                f"{response.text}"
            )

    assert tested_operations == 9, (
        f"Expected to test 9 admin operations, "
        f"but tested {tested_operations}."
    )
