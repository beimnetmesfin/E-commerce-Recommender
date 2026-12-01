
import pytest
from uuid import UUID

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.main import app
from bamo.database.base import Base
from bamo.database.session import get_db
from bamo.database.models.tenant import Tenant
from bamo.database.models.api_key import APIKey
from bamo.authentication.api_keys import create_api_key
from bamo.core.security import hash_api_key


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
    """Create a test client using the isolated database."""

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

    auth_key_a, raw_auth_key_a = create_api_key(
        tenant_id=tenant_a.id,
        name="Tenant A Authentication Key",
    )

    target_key_a, raw_target_key_a = create_api_key(
        tenant_id=tenant_a.id,
        name="Tenant A Target Key",
    )

    key_b, raw_key_b = create_api_key(
        tenant_id=tenant_b.id,
        name="Tenant B API Key",
    )

    db_session.add_all([
        auth_key_a,
        target_key_a,
        key_b,
    ])

    db_session.commit()

    return {
        "tenant_a": tenant_a,
        "tenant_b": tenant_b,
        "auth_key_a": auth_key_a,
        "raw_auth_key_a": raw_auth_key_a,
        "target_key_a": target_key_a,
        "raw_target_key_a": raw_target_key_a,
        "key_b": key_b,
        "raw_key_b": raw_key_b,
    }


def test_tenant_can_rotate_own_api_key(
    client,
    db_session,
    two_tenants_api_keys,
):
    data = two_tenants_api_keys

    response = client.post(
        f"/api/v1/auth/api-keys/{data['target_key_a'].id}/rotate",
        headers={"X-API-Key": data["raw_auth_key_a"]},
    )

    assert response.status_code == 200

    result = response.json()

    assert result["message"] == "API key rotated successfully."
    assert result["name"] == "Tenant A Target Key"
    assert result["api_key"].startswith("bamo_live_")

    old_key = db_session.get(
        APIKey,
        data["target_key_a"].id,
    )

    new_key = db_session.get(
        APIKey,
        UUID(result["id"]),
    )

    assert old_key is not None
    assert old_key.is_active is False

    assert new_key is not None
    assert new_key.is_active is True
    assert new_key.tenant_id == data["tenant_a"].id
    assert new_key.key_hash == hash_api_key(result["api_key"])


def test_old_key_fails_and_new_key_authenticates(
    client,
    two_tenants_api_keys,
):
    data = two_tenants_api_keys

    response = client.post(
        f"/api/v1/auth/api-keys/{data['target_key_a'].id}/rotate",
        headers={"X-API-Key": data["raw_auth_key_a"]},
    )

    assert response.status_code == 200

    new_raw_key = response.json()["api_key"]

    old_key_response = client.get(
        "/api/v1/auth/me",
        headers={
            "X-API-Key": data["raw_target_key_a"],
        },
    )

    assert old_key_response.status_code == 401

    new_key_response = client.get(
        "/api/v1/auth/me",
        headers={
            "X-API-Key": new_raw_key,
        },
    )

    assert new_key_response.status_code == 200
    assert new_key_response.json()["tenant_id"] == str(
        data["tenant_a"].id
    )


def test_tenant_cannot_rotate_another_tenants_key(
    client,
    two_tenants_api_keys,
):
    data = two_tenants_api_keys

    response = client.post(
        f"/api/v1/auth/api-keys/{data['key_b'].id}/rotate",
        headers={"X-API-Key": data["raw_auth_key_a"]},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == (
        "Active API key not found."
    )

    tenant_b_auth_response = client.get(
        "/api/v1/auth/me",
        headers={"X-API-Key": data["raw_key_b"]},
    )

    assert tenant_b_auth_response.status_code == 200


def test_rotating_nonexistent_key_returns_404(
    client,
    two_tenants_api_keys,
):
    from uuid import uuid4

    data = two_tenants_api_keys

    response = client.post(
        f"/api/v1/auth/api-keys/{uuid4()}/rotate",
        headers={"X-API-Key": data["raw_auth_key_a"]},
    )

    assert response.status_code == 404


def test_revoked_key_cannot_be_rotated(
    client,
    db_session,
    two_tenants_api_keys,
):
    data = two_tenants_api_keys

    target_key = db_session.get(
        APIKey,
        data["target_key_a"].id,
    )

    target_key.is_active = False
    db_session.commit()

    response = client.post(
        f"/api/v1/auth/api-keys/{data['target_key_a'].id}/rotate",
        headers={"X-API-Key": data["raw_auth_key_a"]},
    )

    assert response.status_code == 404


def test_unauthenticated_user_cannot_rotate_key(
    client,
    two_tenants_api_keys,
):
    data = two_tenants_api_keys

    response = client.post(
        f"/api/v1/auth/api-keys/{data['target_key_a'].id}/rotate",
    )

    assert response.status_code == 401
