
import pytest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.main import app
from bamo.database.base import Base
from bamo.database.models import APIKey, Tenant
from bamo.database.session import get_db

from tests.api.test_security_headers import assert_security_headers

TEST_ADMIN_TOKEN = (
    "test-admin-token-12345678901234567890"
)


@pytest.fixture
def test_engine():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(bind=engine)

    yield engine

    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture
def client(test_engine):
    TestingSessionLocal = sessionmaker(
        bind=test_engine,
        autoflush=False,
        expire_on_commit=False,
    )

    def override_get_db():
        db = TestingSessionLocal()

        try:
            yield db
        finally:
            db.close()

    previous_overrides = app.dependency_overrides.copy()

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
    app.dependency_overrides.update(previous_overrides)


@pytest.fixture
def admin_headers(monkeypatch):
    monkeypatch.setenv(
        "ADMIN_API_TOKEN",
        TEST_ADMIN_TOKEN,
    )

    return {
        "Authorization": f"Bearer {TEST_ADMIN_TOKEN}"
    }


def provision_test_tenant(client, headers):
    response = client.post(
        "/api/v1/admin/tenants",
        headers=headers,
        json={
            "name": "Test Ecommerce",
            "slug": "test-ecommerce",
            "api_key_name": "Test API Key",
        },
    )

    assert response.status_code == 201

    return response.json()


def test_admin_can_provision_tenant(
    client,
    admin_headers,
):
    data = provision_test_tenant(
        client,
        admin_headers,
    )

    assert data["name"] == "Test Ecommerce"
    assert data["slug"] == "test-ecommerce"
    assert data["is_active"] is True
    assert data["api_key"].startswith("bamo_live_")


def test_provisioned_api_key_authenticates(
    client,
    admin_headers,
):
    data = provision_test_tenant(
        client,
        admin_headers,
    )

    response = client.get(
        "/api/v1/auth/me",
        headers={
            "X-API-Key": data["api_key"]
        },
    )

    assert response.status_code == 200
    assert response.json()["tenant_id"] == data["id"]


def test_duplicate_tenant_slug_is_rejected(
    client,
    admin_headers,
):
    provision_test_tenant(
        client,
        admin_headers,
    )

    response = client.post(
        "/api/v1/admin/tenants",
        headers=admin_headers,
        json={
            "name": "Another Ecommerce",
            "slug": "test-ecommerce",
        },
    )

    assert response.status_code == 409
    assert_security_headers(response)


def test_admin_can_list_tenants(
    client,
    admin_headers,
):
    provision_test_tenant(
        client,
        admin_headers,
    )

    response = client.get(
        "/api/v1/admin/tenants",
        headers=admin_headers,
    )

    assert response.status_code == 200
    assert len(response.json()) == 1
    assert response.json()[0]["slug"] == "test-ecommerce"

    # Raw API keys must never appear in tenant listings.
    assert "api_key" not in response.json()[0]


def test_admin_can_inspect_tenant(
    client,
    admin_headers,
):
    data = provision_test_tenant(
        client,
        admin_headers,
    )

    response = client.get(
        f"/api/v1/admin/tenants/{data['id']}",
        headers=admin_headers,
    )

    assert response.status_code == 200
    assert response.json()["id"] == data["id"]


def test_admin_can_suspend_tenant(
    client,
    admin_headers,
):
    data = provision_test_tenant(
        client,
        admin_headers,
    )

    response = client.post(
        f"/api/v1/admin/tenants/{data['id']}/suspend",
        headers=admin_headers,
    )

    assert response.status_code == 200
    assert response.json()["is_active"] is False


def test_suspended_tenant_api_key_is_rejected(
    client,
    admin_headers,
):
    data = provision_test_tenant(
        client,
        admin_headers,
    )

    client.post(
        f"/api/v1/admin/tenants/{data['id']}/suspend",
        headers=admin_headers,
    )

    response = client.get(
        "/api/v1/auth/me",
        headers={
            "X-API-Key": data["api_key"]
        },
    )

    assert response.status_code == 401


def test_admin_can_reactivate_tenant(
    client,
    admin_headers,
):
    data = provision_test_tenant(
        client,
        admin_headers,
    )

    client.post(
        f"/api/v1/admin/tenants/{data['id']}/suspend",
        headers=admin_headers,
    )

    response = client.post(
        f"/api/v1/admin/tenants/{data['id']}/reactivate",
        headers=admin_headers,
    )

    assert response.status_code == 200
    assert response.json()["is_active"] is True


def test_reactivated_tenant_api_key_works_again(
    client,
    admin_headers,
):
    data = provision_test_tenant(
        client,
        admin_headers,
    )

    tenant_url = "/api/v1/auth/me"

    client.post(
        f"/api/v1/admin/tenants/{data['id']}/suspend",
        headers=admin_headers,
    )

    suspended_response = client.get(
        tenant_url,
        headers={
            "X-API-Key": data["api_key"]
        },
    )

    assert suspended_response.status_code == 401

    client.post(
        f"/api/v1/admin/tenants/{data['id']}/reactivate",
        headers=admin_headers,
    )

    reactivated_response = client.get(
        tenant_url,
        headers={
            "X-API-Key": data["api_key"]
        },
    )

    assert reactivated_response.status_code == 200


def test_nonexistent_tenant_returns_404(
    client,
    admin_headers,
):
    response = client.get(
        "/api/v1/admin/tenants/00000000-0000-0000-0000-000000000001",
        headers=admin_headers,
    )

    assert response.status_code == 404
    assert_security_headers(response)


def test_tenant_api_key_cannot_access_admin_endpoints(
    client,
    admin_headers,
):
    data = provision_test_tenant(
        client,
        admin_headers,
    )

    response = client.get(
        "/api/v1/admin/tenants",
        headers={
            "X-API-Key": data["api_key"]
        },
    )

    assert response.status_code == 401


def test_admin_endpoints_require_admin_token(client):
    response = client.get(
        "/api/v1/admin/tenants",
    )

    assert response.status_code == 401


def test_admin_api_key_creation_does_not_log_untrusted_values(
    client,
    admin_headers,
    caplog,
):
    import logging

    tenant = provision_test_tenant(
        client,
        admin_headers,
    )

    suspicious_name = (
        "SENSITIVE-API-KEY-NAME-92841\n"
        "FORGED-LOG-ENTRY"
    )

    with caplog.at_level(
        logging.INFO,
        logger="bamo.api.v1.admin",
    ):
        response = client.post(
            f"/api/v1/admin/tenants/{tenant['id']}/api-keys",
            headers=admin_headers,
            json={"name": suspicious_name},
        )

    assert response.status_code == 201

    data = response.json()
    raw_api_key = data["api_key"]

    assert data["name"] == suspicious_name
    assert raw_api_key.startswith("bamo_live_")

    # Operational identifiers must remain available in logs.
    assert data["id"] in caplog.text
    assert tenant["id"] in caplog.text

    # Caller-controlled names and raw credentials must never be logged.
    assert suspicious_name not in caplog.text
    assert "SENSITIVE-API-KEY-NAME-92841" not in caplog.text
    assert "FORGED-LOG-ENTRY" not in caplog.text
    assert raw_api_key not in caplog.text
