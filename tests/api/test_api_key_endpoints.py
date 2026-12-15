
import pytest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.main import app
from bamo.database.base import Base
from bamo.database.session import get_db
from bamo.database.models.tenant import Tenant
from bamo.authentication.api_keys import create_api_key

from tests.api.test_security_headers import assert_security_headers

@pytest.fixture
def db_session():
    """Create an isolated in-memory SQLite database."""

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(bind=engine)

    TestingSessionLocal = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    with TestingSessionLocal() as session:
        yield session

    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture
def client(db_session):
    """Create a FastAPI client using the test database."""

    def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db

    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()


@pytest.fixture
def two_tenants_api_keys(db_session):
    """Create two tenants with independent API keys."""

    tenant_a = Tenant(
        name="Electronics Store",
        slug="electronics-store",
    )

    tenant_b = Tenant(
        name="Fashion Store",
        slug="fashion-store",
    )

    db_session.add_all([tenant_a, tenant_b])
    db_session.flush()

    api_key_a, raw_key_a = create_api_key(
        tenant_id=tenant_a.id,
        name="Electronics API Key",
    )

    api_key_b, raw_key_b = create_api_key(
        tenant_id=tenant_b.id,
        name="Fashion API Key",
    )

    db_session.add_all([api_key_a, api_key_b])
    db_session.commit()

    return (
        tenant_a,
        api_key_a,
        raw_key_a,
        tenant_b,
        api_key_b,
        raw_key_b,
    )


def test_tenant_can_revoke_own_api_key(
    client,
    two_tenants_api_keys,
):
    """A tenant can successfully revoke its own API key."""

    (
        tenant_a,
        api_key_a,
        raw_key_a,
        _,
        _,
        _,
    ) = two_tenants_api_keys

    response = client.delete(
        f"/api/v1/auth/api-keys/{api_key_a.id}",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["message"] == "API key revoked successfully."
    assert data["api_key_id"] == str(api_key_a.id)

    # The revoked key must no longer authenticate.
    auth_response = client.get(
        "/api/v1/auth/me",
        headers={"X-API-Key": raw_key_a},
    )

    assert auth_response.status_code == 401


def test_unauthenticated_request_cannot_revoke_api_key(
    client,
    two_tenants_api_keys,
):
    """A request without an API key must be rejected."""

    (
        _,
        api_key_a,
        _,
        _,
        _,
        _,
    ) = two_tenants_api_keys

    response = client.delete(
        f"/api/v1/auth/api-keys/{api_key_a.id}"
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "API key is required."


def test_tenant_cannot_revoke_another_tenants_api_key(
    client,
    two_tenants_api_keys,
):
    """Tenant A must not revoke Tenant B's API key."""

    (
        _,
        _,
        raw_key_a,
        _,
        api_key_b,
        raw_key_b,
    ) = two_tenants_api_keys

    response = client.delete(
        f"/api/v1/auth/api-keys/{api_key_b.id}",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "API key not found."
    assert_security_headers(response)

    # Tenant B's API key must remain active.
    auth_response = client.get(
        "/api/v1/auth/me",
        headers={"X-API-Key": raw_key_b},
    )

    assert auth_response.status_code == 200



def test_revoking_nonexistent_api_key_returns_404(
    client,
    two_tenants_api_keys,
):
    """An unknown API key ID must return 404."""

    from uuid import uuid4

    (
        _,
        _,
        raw_key_a,
        _,
        _,
        _,
    ) = two_tenants_api_keys

    response = client.delete(
        f"/api/v1/auth/api-keys/{uuid4()}",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "API key not found."
    assert_security_headers(response)
