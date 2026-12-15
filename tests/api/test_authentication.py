from datetime import datetime, timedelta, timezone

import pytest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from bamo.main import app
from bamo.database.base import Base
from bamo.database.session import get_db
from bamo.database.models.tenant import Tenant
from bamo.database.models.api_key import APIKey
from bamo.authentication.api_keys import create_api_key
from bamo.core.security import hash_api_key


@pytest.fixture
def db_session(tmp_path):
    """Create an isolated file-backed SQLite database."""

    database_path = tmp_path / "authentication_test.db"

    engine = create_engine(
        f"sqlite:///{database_path}",
        connect_args={"check_same_thread": False},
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

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


@pytest.fixture
def tenant_api_key(db_session):
    """Create a test tenant and its API key."""

    tenant = Tenant(
        name="Test Store",
        slug="test-store",
    )

    db_session.add(tenant)
    db_session.flush()

    api_key_record, raw_api_key = create_api_key(
        tenant_id=tenant.id,
        name="Test API Key",
    )

    db_session.add(api_key_record)
    db_session.commit()

    return tenant, raw_api_key


@pytest.fixture
def two_tenants_api_keys(db_session):
    """Create two independent tenants with separate API keys."""

    tenant_a = Tenant(
        name="Ethiopian Electronics Store",
        slug="electronics-store",
    )

    tenant_b = Tenant(
        name="Ethiopian Fashion Store",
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

    return tenant_a, raw_key_a, tenant_b, raw_key_b


def test_valid_api_key_returns_tenant(
    client,
    tenant_api_key,
):
    tenant, raw_api_key = tenant_api_key

    response = client.get(
        "/api/v1/auth/me",
        headers={"X-API-Key": raw_api_key},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["tenant_id"] == str(tenant.id)
    assert data["tenant_name"] == "Test Store"
    assert data["tenant_slug"] == "test-store"
    assert data["is_active"] is True


def test_missing_api_key_returns_401(client):
    response = client.get("/api/v1/auth/me")

    assert response.status_code == 401
    assert response.json()["detail"] == "API key is required."


def test_invalid_api_key_returns_401(client):
    response = client.get(
        "/api/v1/auth/me",
        headers={"X-API-Key": "invalid-api-key"},
    )

    assert response.status_code == 401
    assert response.json()["detail"] == (
        "Invalid or inactive API key."
    )


def test_expired_api_key_returns_401(
    client,
    db_session,
    tenant_api_key,
):
    _, raw_api_key = tenant_api_key

    api_key_record = db_session.scalar(
        select(APIKey).where(
            APIKey.key_hash == hash_api_key(raw_api_key)
        )
    )

    api_key_record.expires_at = (
        datetime.now(timezone.utc) - timedelta(days=1)
    )

    db_session.commit()

    response = client.get(
        "/api/v1/auth/me",
        headers={"X-API-Key": raw_api_key},
    )

    assert response.status_code == 401
    assert response.json()["detail"] == (
        "Invalid or inactive API key."
    )


def test_revoked_api_key_returns_401(
    client,
    db_session,
    tenant_api_key,
):
    _, raw_api_key = tenant_api_key

    api_key_record = db_session.scalar(
        select(APIKey).where(
            APIKey.key_hash == hash_api_key(raw_api_key)
        )
    )

    api_key_record.is_active = False
    db_session.commit()

    response = client.get(
        "/api/v1/auth/me",
        headers={"X-API-Key": raw_api_key},
    )

    assert response.status_code == 401
    assert response.json()["detail"] == (
        "Invalid or inactive API key."
    )


def test_inactive_tenant_returns_401(
    client,
    db_session,
    tenant_api_key,
):
    tenant, raw_api_key = tenant_api_key

    tenant.is_active = False
    db_session.commit()

    response = client.get(
        "/api/v1/auth/me",
        headers={"X-API-Key": raw_api_key},
    )

    assert response.status_code == 401
    assert response.json()["detail"] == (
        "Invalid or inactive API key."
    )


def test_valid_api_key_updates_last_used_at(
    client,
    db_session,
    tenant_api_key,
):
    _, raw_api_key = tenant_api_key
    key_hash = hash_api_key(raw_api_key)

    api_key_record = db_session.scalar(
        select(APIKey).where(
            APIKey.key_hash == key_hash
        )
    )

    assert api_key_record.last_used_at is None

    response = client.get(
        "/api/v1/auth/me",
        headers={"X-API-Key": raw_api_key},
    )

    assert response.status_code == 200

    # Verify persistence using a genuinely separate session.
    VerificationSessionLocal = sessionmaker(
        bind=db_session.get_bind(),
        autoflush=False,
        expire_on_commit=False,
    )

    with VerificationSessionLocal() as verification_session:
        persisted_api_key = verification_session.scalar(
            select(APIKey).where(
                APIKey.key_hash == key_hash
            )
        )

        assert persisted_api_key is not None
        assert persisted_api_key.last_used_at is not None


def test_each_api_key_identifies_its_own_tenant(
    client,
    two_tenants_api_keys,
):
    tenant_a, raw_key_a, tenant_b, raw_key_b = (
        two_tenants_api_keys
    )

    response_a = client.get(
        "/api/v1/auth/me",
        headers={"X-API-Key": raw_key_a},
    )

    response_b = client.get(
        "/api/v1/auth/me",
        headers={"X-API-Key": raw_key_b},
    )

    assert response_a.status_code == 200
    assert response_b.status_code == 200

    data_a = response_a.json()
    data_b = response_b.json()

    # Tenant A's key must identify Tenant A.
    assert data_a["tenant_id"] == str(tenant_a.id)
    assert data_a["tenant_slug"] == "electronics-store"

    # Tenant B's key must identify Tenant B.
    assert data_b["tenant_id"] == str(tenant_b.id)
    assert data_b["tenant_slug"] == "fashion-store"

    # The two tenants must remain distinct.
    assert data_a["tenant_id"] != data_b["tenant_id"]


@pytest.mark.parametrize(
    "failure_reason",
    ["invalid", "expired", "revoked", "inactive_tenant"],
)
def test_failed_authentication_does_not_update_last_used_at(
    failure_reason,
    client,
    db_session,
    tenant_api_key,
):
    tenant, raw_api_key = tenant_api_key
    key_hash = hash_api_key(raw_api_key)

    api_key_record = db_session.scalar(
        select(APIKey).where(APIKey.key_hash == key_hash)
    )

    # Use an existing timestamp so we can verify that failed
    # authentication does not change it.
    original_last_used_at = datetime(
        2020, 1, 1, tzinfo=timezone.utc
    )

    api_key_record.last_used_at = original_last_used_at

    submitted_key = raw_api_key

    if failure_reason == "invalid":
        submitted_key = "invalid-api-key"

    elif failure_reason == "expired":
        api_key_record.expires_at = (
            datetime.now(timezone.utc) - timedelta(days=1)
        )

    elif failure_reason == "revoked":
        api_key_record.is_active = False

    elif failure_reason == "inactive_tenant":
        tenant.is_active = False

    db_session.commit()

    # Capture the actual database representation. SQLite may
    # return timezone-naive datetimes for timezone-aware columns.
    db_session.refresh(api_key_record)
    persisted_original_timestamp = api_key_record.last_used_at

    response = client.get(
        "/api/v1/auth/me",
        headers={"X-API-Key": submitted_key},
    )

    assert response.status_code == 401

    db_session.refresh(api_key_record)

    assert (
        api_key_record.last_used_at
        == persisted_original_timestamp
    )
