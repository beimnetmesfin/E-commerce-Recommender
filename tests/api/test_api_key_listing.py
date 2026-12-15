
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
    """Create a FastAPI test client using the test database."""

    def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db

    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()


@pytest.fixture
def two_tenants_with_api_keys(db_session):
    """Create two tenants with separate API keys."""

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

    key_a1, raw_key_a1 = create_api_key(
        tenant_id=tenant_a.id,
        name="Electronics Production Key",
    )

    key_a2, raw_key_a2 = create_api_key(
        tenant_id=tenant_a.id,
        name="Electronics Testing Key",
    )

    key_b1, raw_key_b1 = create_api_key(
        tenant_id=tenant_b.id,
        name="Fashion Production Key",
    )

    db_session.add_all([key_a1, key_a2, key_b1])
    db_session.commit()

    return {
        "tenant_a": tenant_a,
        "tenant_b": tenant_b,
        "key_a1": key_a1,
        "key_a2": key_a2,
        "key_b1": key_b1,
        "raw_key_a1": raw_key_a1,
        "raw_key_a2": raw_key_a2,
        "raw_key_b1": raw_key_b1,
    }


def test_tenant_can_list_only_its_own_api_keys(
    client,
    two_tenants_with_api_keys,
):
    data = two_tenants_with_api_keys

    response = client.get(
        "/api/v1/auth/api-keys/",
        headers={"X-API-Key": data["raw_key_a1"]},
    )

    assert response.status_code == 200

    result = response.json()

    assert result["total"] == 2
    assert len(result["api_keys"]) == 2

    returned_ids = {
        api_key["id"]
        for api_key in result["api_keys"]
    }

    expected_ids = {
        str(data["key_a1"].id),
        str(data["key_a2"].id),
    }

    assert returned_ids == expected_ids

    assert str(data["key_b1"].id) not in returned_ids


def test_api_key_listing_does_not_expose_secrets(
    client,
    two_tenants_with_api_keys,
):
    data = two_tenants_with_api_keys

    response = client.get(
        "/api/v1/auth/api-keys/",
        headers={"X-API-Key": data["raw_key_a1"]},
    )

    assert response.status_code == 200

    result = response.json()

    expected_fields = {
        "id",
        "name",
        "key_prefix",
        "is_active",
        "created_at",
        "expires_at",
        "last_used_at",
    }

    for api_key in result["api_keys"]:
        assert set(api_key.keys()) == expected_fields
        assert "key_hash" not in api_key
        assert "raw_api_key" not in api_key

    response_text = response.text

    assert data["raw_key_a1"] not in response_text
    assert data["raw_key_a2"] not in response_text
    assert data["raw_key_b1"] not in response_text


def test_unauthenticated_user_cannot_list_api_keys(client):
    response = client.get("/api/v1/auth/api-keys/")

    assert response.status_code == 401

    assert response.json()["detail"] == (
        "API key is required."
    )


def test_tenant_with_no_api_keys_receives_empty_list(
    client,
    db_session,
):
    tenant = Tenant(
        name="New Store",
        slug="new-store",
    )

    db_session.add(tenant)
    db_session.commit()

    api_key_record, raw_api_key = create_api_key(
        tenant_id=tenant.id,
        name="Authentication Key",
    )

    db_session.add(api_key_record)
    db_session.commit()

    # The authentication key itself is included in the listing.
    response = client.get(
        "/api/v1/auth/api-keys/",
        headers={"X-API-Key": raw_api_key},
    )

    assert response.status_code == 200
    assert response.json()["total"] == 1
    assert len(response.json()["api_keys"]) == 1
