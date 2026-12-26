
from datetime import datetime, timedelta, timezone
from uuid import UUID

import pytest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.main import app
from bamo.database.base import Base
from bamo.database.session import get_db
from bamo.database.models.tenant import Tenant
from bamo.database.models.api_key import APIKey
from bamo.core.security import hash_api_key
from bamo.authentication.api_keys import create_api_key

from tests.api.test_security_headers import assert_security_headers

@pytest.fixture
def db_session():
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
    def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db

    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()


@pytest.fixture
def two_tenants(db_session):
    tenant_a = Tenant(
        name="Electronics Store",
        slug="electronics-store",
    )

    tenant_b = Tenant(
        name="Fashion Store",
        slug="fashion-store",
    )

    db_session.add_all([tenant_a, tenant_b])
    db_session.commit()

    return tenant_a, tenant_b


@pytest.fixture
def authenticated_tenant(db_session):
    tenant = Tenant(
        name="Test Store",
        slug="test-store",
    )

    db_session.add(tenant)
    db_session.flush()

    key_record, raw_key = create_api_key(
        tenant_id=tenant.id,
        name="Initial API Key",
    )

    db_session.add(key_record)
    db_session.commit()

    return tenant, raw_key


def test_tenant_can_create_api_key(
    client,
    db_session,
    authenticated_tenant,
):
    tenant, raw_key = authenticated_tenant

    response = client.post(
        "/api/v1/auth/api-keys/",
        headers={"X-API-Key": raw_key},
        json={"name": "Production API Key"},
    )

    assert response.status_code == 201

    data = response.json()

    assert data["message"] == "API key created successfully."
    assert data["name"] == "Production API Key"
    assert data["api_key"].startswith("bamo_live_")
    assert data["key_prefix"] == data["api_key"][:16]

    stored_key = db_session.scalar(
        select(APIKey).where(
            APIKey.id == UUID(data["id"])
        )
    )

    assert stored_key is not None
    assert stored_key.tenant_id == tenant.id
    assert stored_key.key_hash == hash_api_key(data["api_key"])
    assert stored_key.key_hash != data["api_key"]


def test_created_api_key_can_authenticate(
    client,
    authenticated_tenant,
):
    tenant, raw_key = authenticated_tenant

    creation_response = client.post(
        "/api/v1/auth/api-keys/",
        headers={"X-API-Key": raw_key},
        json={"name": "New Authentication Key"},
    )

    assert creation_response.status_code == 201

    new_api_key = creation_response.json()["api_key"]

    authentication_response = client.get(
        "/api/v1/auth/me",
        headers={"X-API-Key": new_api_key},
    )

    assert authentication_response.status_code == 200
    assert authentication_response.json()["tenant_id"] == str(
        tenant.id
    )


def test_unauthenticated_user_cannot_create_api_key(client):
    response = client.post(
        "/api/v1/auth/api-keys/",
        json={"name": "Unauthorized Key"},
    )

    assert response.status_code == 401


def test_invalid_api_key_name_is_rejected(
    client,
    authenticated_tenant,
):
    _, raw_key = authenticated_tenant

    response = client.post(
        "/api/v1/auth/api-keys/",
        headers={"X-API-Key": raw_key},
        json={"name": ""},
    )

    assert response.status_code == 422
    assert_security_headers(response)


def test_api_key_creation_rejects_unknown_fields(
    client,
    authenticated_tenant,
):
    _, raw_key = authenticated_tenant

    response = client.post(
        "/api/v1/auth/api-keys/",
        headers={"X-API-Key": raw_key},
        json={
            "name": "Production Key",
            "tenant_id": "another-tenant",
        },
    )

    assert response.status_code == 422
    assert_security_headers(response)


def test_api_key_creation_accepts_expiration(
    client,
    db_session,
    authenticated_tenant,
):
    tenant, raw_key = authenticated_tenant

    expires_at = (
        datetime.now(timezone.utc) + timedelta(days=30)
    )

    response = client.post(
        "/api/v1/auth/api-keys/",
        headers={"X-API-Key": raw_key},
        json={
            "name": "Temporary API Key",
            "expires_at": expires_at.isoformat(),
        },
    )

    assert response.status_code == 201

    data = response.json()

    stored_key = db_session.scalar(
        select(APIKey).where(
            APIKey.id == UUID(data["id"])
        )
    )

    assert stored_key is not None
    assert stored_key.tenant_id == tenant.id
    assert stored_key.expires_at is not None


def test_api_key_creation_uses_authenticated_tenant(
    client,
    db_session,
    two_tenants,
):
    tenant_a, tenant_b = two_tenants

    initial_key, raw_key = create_api_key(
        tenant_id=tenant_a.id,
        name="Tenant A Initial Key",
    )

    db_session.add(initial_key)
    db_session.commit()

    response = client.post(
        "/api/v1/auth/api-keys/",
        headers={"X-API-Key": raw_key},
        json={
            "name": "Tenant A New Key",
        },
    )

    assert response.status_code == 201

    created_key = db_session.scalar(
        select(APIKey).where(
            APIKey.id == UUID(response.json()["id"])
        )
    )

    assert created_key is not None
    assert created_key.tenant_id == tenant_a.id
    assert created_key.tenant_id != tenant_b.id

def test_create_api_key_without_expiration_is_allowed(
    authenticated_tenant,
):
    tenant, _ = authenticated_tenant

    api_key, raw_key = create_api_key(
        tenant_id=tenant.id,
        name="Permanent Key",
    )

    assert api_key.expires_at is None
    assert raw_key.startswith("bamo_live_")


def test_create_api_key_with_future_expiration_is_allowed(
    authenticated_tenant,
):
    tenant, _ = authenticated_tenant

    expires_at = datetime.now(timezone.utc) + timedelta(days=30)

    api_key, raw_key = create_api_key(
        tenant_id=tenant.id,
        name="Future Key",
        expires_at=expires_at,
    )

    assert api_key.expires_at == expires_at
    assert raw_key.startswith("bamo_live_")


def test_create_api_key_rejects_timezone_naive_expiration(
    authenticated_tenant,
):
    tenant, _ = authenticated_tenant

    expires_at = datetime.now() + timedelta(days=30)

    with pytest.raises(
        ValueError,
        match="Expiration date must include a timezone",
    ):
        create_api_key(
            tenant_id=tenant.id,
            name="Naive Key",
            expires_at=expires_at,
        )


def test_create_api_key_rejects_past_expiration(
    authenticated_tenant,
):
    tenant, _ = authenticated_tenant

    expires_at = datetime.now(timezone.utc) - timedelta(days=1)

    with pytest.raises(
        ValueError,
        match="Expiration date must be in the future",
    ):
        create_api_key(
            tenant_id=tenant.id,
            name="Expired Key",
            expires_at=expires_at,
        )
