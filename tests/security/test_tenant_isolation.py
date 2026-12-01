
import pytest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.main import app
from bamo.database.base import Base
from bamo.database.session import get_db
from bamo.database.models import Tenant, APIKey
from bamo.authentication.api_keys import create_api_key


@pytest.fixture
def db_session():
    """Create an isolated in-memory database."""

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
    """Use the isolated database for API requests."""

    previous_overrides = app.dependency_overrides.copy()

    def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db

    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous_overrides)


@pytest.fixture
def two_tenants(db_session):
    """Create two independent tenants and their API keys."""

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


def test_tenant_a_cannot_access_tenant_b_api_keys(
    client,
    two_tenants,
):
    """Tenant A must only see its own API keys."""

    data = two_tenants

    response = client.get(
        "/api/v1/auth/api-keys/",
        headers={
            "X-API-Key": data["raw_auth_key_a"],
        },
    )

    assert response.status_code == 200

    result = response.json()

    returned_ids = {
        item["id"]
        for item in result["api_keys"]
    }

    assert str(data["auth_key_a"].id) in returned_ids
    assert str(data["target_key_a"].id) in returned_ids

    assert str(data["key_b"].id) not in returned_ids
    assert result["total"] == 2


def test_tenant_a_cannot_rotate_or_revoke_tenant_b_key(
    client,
    db_session,
    two_tenants,
):
    """Tenant A must not modify Tenant B's API key."""

    data = two_tenants

    headers = {
        "X-API-Key": data["raw_auth_key_a"],
    }

    # Attempt to rotate Tenant B's key.
    rotate_response = client.post(
        f"/api/v1/auth/api-keys/{data['key_b'].id}/rotate",
        headers=headers,
    )

    assert rotate_response.status_code == 404

    # Attempt to revoke Tenant B's key.
    revoke_response = client.delete(
        f"/api/v1/auth/api-keys/{data['key_b'].id}",
        headers=headers,
    )

    assert revoke_response.status_code == 404

    # Verify Tenant B's key is still active.
    db_session.refresh(data["key_b"])

    assert data["key_b"].is_active is True

    # Verify Tenant B can still authenticate.
    tenant_b_response = client.get(
        "/api/v1/auth/me",
        headers={
            "X-API-Key": data["raw_key_b"],
        },
    )

    assert tenant_b_response.status_code == 200

    assert tenant_b_response.json()["tenant_id"] == str(
        data["tenant_b"].id
    )


def test_each_tenant_can_only_manage_its_own_profile(
    client,
    two_tenants,
):
    """Profile operations must use the authenticated tenant."""

    data = two_tenants

    # Tenant A updates its own profile.
    update_response = client.patch(
        "/api/v1/tenants/me",
        headers={
            "X-API-Key": data["raw_auth_key_a"],
        },
        json={
            "name": "Updated Electronics Store",
        },
    )

    assert update_response.status_code == 200

    # Tenant A sees its updated profile.
    tenant_a_response = client.get(
        "/api/v1/tenants/me",
        headers={
            "X-API-Key": data["raw_auth_key_a"],
        },
    )

    assert tenant_a_response.status_code == 200

    assert tenant_a_response.json()["name"] == (
        "Updated Electronics Store"
    )

    # Tenant B's profile remains unchanged.
    tenant_b_response = client.get(
        "/api/v1/tenants/me",
        headers={
            "X-API-Key": data["raw_key_b"],
        },
    )

    assert tenant_b_response.status_code == 200

    assert tenant_b_response.json()["name"] == "Fashion Store"
