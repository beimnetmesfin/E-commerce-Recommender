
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
def tenant_data(db_session):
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

    key_a, raw_key_a = create_api_key(
        tenant_id=tenant_a.id,
        name="Tenant A Key",
    )

    key_b, raw_key_b = create_api_key(
        tenant_id=tenant_b.id,
        name="Tenant B Key",
    )

    db_session.add_all([key_a, key_b])
    db_session.commit()

    return {
        "tenant_a": tenant_a,
        "tenant_b": tenant_b,
        "raw_key_a": raw_key_a,
        "raw_key_b": raw_key_b,
    }


def test_tenant_can_retrieve_own_profile(
    client,
    tenant_data,
):
    data = tenant_data

    response = client.get(
        "/api/v1/tenants/me",
        headers={"X-API-Key": data["raw_key_a"]},
    )

    assert response.status_code == 200

    result = response.json()

    assert result["id"] == str(data["tenant_a"].id)
    assert result["name"] == "Electronics Store"
    assert result["slug"] == "electronics-store"
    assert result["is_active"] is True


def test_tenant_can_update_own_profile(
    client,
    tenant_data,
):
    data = tenant_data

    response = client.patch(
        "/api/v1/tenants/me",
        headers={"X-API-Key": data["raw_key_a"]},
        json={"name": "Updated Electronics Store"},
    )

    assert response.status_code == 200
    assert response.json()["name"] == "Updated Electronics Store"


def test_updated_profile_is_persisted(
    client,
    tenant_data,
):
    data = tenant_data
    headers = {"X-API-Key": data["raw_key_a"]}

    client.patch(
        "/api/v1/tenants/me",
        headers=headers,
        json={"name": "New Store Name"},
    )

    response = client.get(
        "/api/v1/tenants/me",
        headers=headers,
    )

    assert response.status_code == 200
    assert response.json()["name"] == "New Store Name"


def test_tenant_cannot_update_another_tenants_profile(
    client,
    tenant_data,
):
    data = tenant_data

    response = client.patch(
        "/api/v1/tenants/me",
        headers={"X-API-Key": data["raw_key_a"]},
        json={"name": "Attempted Unauthorized Change"},
    )

    assert response.status_code == 200

    tenant_b_response = client.get(
        "/api/v1/tenants/me",
        headers={"X-API-Key": data["raw_key_b"]},
    )

    assert tenant_b_response.status_code == 200
    assert tenant_b_response.json()["name"] == "Fashion Store"


def test_profile_update_rejects_empty_name(
    client,
    tenant_data,
):
    data = tenant_data

    response = client.patch(
        "/api/v1/tenants/me",
        headers={"X-API-Key": data["raw_key_a"]},
        json={"name": "   "},
    )

    assert response.status_code == 422


def test_profile_update_rejects_extra_fields(
    client,
    tenant_data,
):
    data = tenant_data

    response = client.patch(
        "/api/v1/tenants/me",
        headers={"X-API-Key": data["raw_key_a"]},
        json={
            "name": "Updated Store",
            "is_active": False,
            "slug": "changed-slug",
        },
    )

    assert response.status_code == 422


def test_profile_access_requires_api_key(client):
    response = client.get("/api/v1/tenants/me")

    assert response.status_code == 401


def test_profile_update_requires_api_key(client):
    response = client.patch(
        "/api/v1/tenants/me",
        json={"name": "Unauthorized Update"},
    )

    assert response.status_code == 401
