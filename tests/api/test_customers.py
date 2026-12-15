
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.main import app
from bamo.database.base import Base
from bamo.database.session import get_db
from bamo.database.models.tenant import Tenant
from bamo.database.models.customer import Customer
from bamo.authentication.api_keys import create_api_key


@pytest.fixture
def db_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(bind=engine)

    testing_session = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    with testing_session() as session:
        yield session

    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture
def client(db_session):
    def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


@pytest.fixture
def two_tenants_api_keys(db_session):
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

    return tenant_a, raw_key_a, tenant_b, raw_key_b


def customer_payload(external_id="CUSTOMER-001"):
    return {
        "external_id": external_id,
        "email": "customer@example.com",
        "display_name": "Test Customer",
    }


# --------------------------------------------------
# CREATE CUSTOMER
# --------------------------------------------------

def test_create_customer_returns_201(
    client,
    two_tenants_api_keys,
):
    tenant_a, raw_key_a, _, _ = two_tenants_api_keys

    response = client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_a},
        json=customer_payload(),
    )

    assert response.status_code == 201

    data = response.json()

    assert data["external_id"] == "CUSTOMER-001"
    assert data["email"] == "customer@example.com"
    assert data["display_name"] == "Test Customer"
    assert data["tenant_id"] == str(tenant_a.id)
    assert data["is_active"] is True


def test_create_duplicate_customer_returns_409(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_a},
        json=customer_payload(),
    )

    response = client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_a},
        json=customer_payload(),
    )

    assert response.status_code == 409


def test_same_external_id_allowed_for_different_tenants(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, raw_key_b = two_tenants_api_keys

    response_a = client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_a},
        json=customer_payload("SHARED-001"),
    )

    response_b = client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_b},
        json=customer_payload("SHARED-001"),
    )

    assert response_a.status_code == 201
    assert response_b.status_code == 201

    assert response_a.json()["tenant_id"] != response_b.json()["tenant_id"]


def test_create_customer_rejects_tenant_id(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, tenant_b, _ = two_tenants_api_keys

    payload = customer_payload()
    payload["tenant_id"] = str(tenant_b.id)

    response = client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_a},
        json=payload,
    )

    assert response.status_code == 422


# --------------------------------------------------
# LIST CUSTOMERS
# --------------------------------------------------

def test_list_customers_returns_tenant_customers(
    client,
    two_tenants_api_keys,
):
    tenant_a, raw_key_a, _, raw_key_b = two_tenants_api_keys

    client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_a},
        json=customer_payload("A-001"),
    )

    client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_a},
        json=customer_payload("A-002"),
    )

    client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_b},
        json=customer_payload("B-001"),
    )

    response = client.get(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 2
    assert len(data["items"]) == 2

    assert all(
        item["tenant_id"] == str(tenant_a.id)
        for item in data["items"]
    )


def test_list_customers_supports_pagination(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    for index in range(3):
        client.post(
            "/api/v1/customers/",
            headers={"X-API-Key": raw_key_a},
            json=customer_payload(f"CUSTOMER-{index}"),
        )

    response = client.get(
        "/api/v1/customers/?limit=2&offset=1",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 200
    assert len(response.json()["items"]) == 2
    assert response.json()["total"] == 3


def test_list_customers_supports_active_filter(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    created = client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_a},
        json=customer_payload("ACTIVE-001"),
    )

    customer_id = created.json()["id"]

    client.patch(
        f"/api/v1/customers/{customer_id}",
        headers={"X-API-Key": raw_key_a},
        json={"is_active": False},
    )

    client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_a},
        json=customer_payload("ACTIVE-002"),
    )

    response = client.get(
        "/api/v1/customers/?is_active=true",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 200
    assert response.json()["total"] == 1
    assert len(response.json()["items"]) == 1
    assert response.json()["items"][0]["is_active"] is True


def test_list_customers_rejects_invalid_limit(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    response = client.get(
        "/api/v1/customers/?limit=200",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 422


# --------------------------------------------------
# GET CUSTOMER
# --------------------------------------------------

def test_get_customer_returns_200(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    created = client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_a},
        json=customer_payload(),
    )

    customer_id = created.json()["id"]

    response = client.get(
        f"/api/v1/customers/{customer_id}",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 200
    assert response.json()["id"] == customer_id


def test_get_missing_customer_returns_404(
    client,
    two_tenants_api_keys,
):
    import uuid

    _, raw_key_a, _, _ = two_tenants_api_keys

    response = client.get(
        f"/api/v1/customers/{uuid.uuid4()}",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 404


def test_tenant_cannot_get_another_tenants_customer(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, raw_key_b = two_tenants_api_keys

    created = client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_b},
        json=customer_payload(),
    )

    customer_id = created.json()["id"]

    response = client.get(
        f"/api/v1/customers/{customer_id}",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 404


# --------------------------------------------------
# UPDATE CUSTOMER
# --------------------------------------------------

def test_update_customer_returns_200(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    created = client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_a},
        json=customer_payload(),
    )

    customer_id = created.json()["id"]

    response = client.patch(
        f"/api/v1/customers/{customer_id}",
        headers={"X-API-Key": raw_key_a},
        json={
            "display_name": "Updated Customer",
            "email": "updated@example.com",
        },
    )

    assert response.status_code == 200
    assert response.json()["display_name"] == "Updated Customer"
    assert response.json()["email"] == "updated@example.com"


def test_tenant_cannot_update_another_tenants_customer(
    client,
    db_session,
    two_tenants_api_keys,
):
    _, raw_key_a, tenant_b, raw_key_b = two_tenants_api_keys

    created = client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_b},
        json=customer_payload(),
    )

    assert created.status_code == 201

    customer_id = UUID(created.json()["id"])

    response = client.patch(
        f"/api/v1/customers/{customer_id}",
        headers={"X-API-Key": raw_key_a},
        json={"display_name": "Unauthorized Update"},
    )

    assert response.status_code == 404

    # Verify Tenant B's customer was not modified.
    stored_customer = db_session.get(Customer, customer_id)

    assert stored_customer is not None
    assert stored_customer.tenant_id == tenant_b.id
    assert stored_customer.display_name == "Test Customer"


def test_update_customer_rejects_tenant_id(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, tenant_b, _ = two_tenants_api_keys

    created = client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_a},
        json=customer_payload(),
    )

    customer_id = created.json()["id"]

    response = client.patch(
        f"/api/v1/customers/{customer_id}",
        headers={"X-API-Key": raw_key_a},
        json={"tenant_id": str(tenant_b.id)},
    )

    assert response.status_code == 422


def test_update_customer_rejects_empty_body(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    created = client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_a},
        json=customer_payload(),
    )

    customer_id = created.json()["id"]

    response = client.patch(
        f"/api/v1/customers/{customer_id}",
        headers={"X-API-Key": raw_key_a},
        json={},
    )

    assert response.status_code == 422


# --------------------------------------------------
# DELETE CUSTOMER
# --------------------------------------------------

def test_delete_customer_returns_204(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    created = client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_a},
        json=customer_payload(),
    )

    customer_id = created.json()["id"]

    response = client.delete(
        f"/api/v1/customers/{customer_id}",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 204
    assert response.content == b""


def test_tenant_cannot_delete_another_tenants_customer(
    client,
    db_session,
    two_tenants_api_keys,
):
    _, raw_key_a, tenant_b, raw_key_b = two_tenants_api_keys

    created = client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_b},
        json=customer_payload(),
    )

    assert created.status_code == 201

    customer_id = UUID(created.json()["id"])

    response = client.delete(
        f"/api/v1/customers/{customer_id}",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 404

    # Verify Tenant B's customer was not deleted.
    stored_customer = db_session.get(Customer, customer_id)

    assert stored_customer is not None
    assert stored_customer.tenant_id == tenant_b.id
    assert stored_customer.display_name == "Test Customer"


# --------------------------------------------------
# AUTHENTICATION
# --------------------------------------------------

def test_create_customer_without_api_key_returns_401(client):
    response = client.post(
        "/api/v1/customers/",
        json=customer_payload(),
    )

    assert response.status_code == 401


def test_create_customer_with_invalid_api_key_returns_401(client):
    response = client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": "invalid-key"},
        json=customer_payload(),
    )

    assert response.status_code == 401


def test_customer_active_status_update_increments_only_owning_tenant_generation(
    client,
    db_session,
    two_tenants_api_keys,
):
    tenant_a, raw_key_a, tenant_b, _ = two_tenants_api_keys

    created = client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_a},
        json=customer_payload(),
    )

    assert created.status_code == 201
    customer_id = created.json()["id"]

    db_session.refresh(tenant_a)
    db_session.refresh(tenant_b)

    generation_before = tenant_a.recommendation_cache_generation
    other_generation_before = tenant_b.recommendation_cache_generation

    response = client.patch(
        f"/api/v1/customers/{customer_id}",
        headers={"X-API-Key": raw_key_a},
        json={"is_active": False},
    )

    assert response.status_code == 200
    assert response.json()["is_active"] is False

    db_session.refresh(tenant_a)
    db_session.refresh(tenant_b)

    assert (
        tenant_a.recommendation_cache_generation
        == generation_before + 1
    )
    assert (
        tenant_b.recommendation_cache_generation
        == other_generation_before
    )


def test_customer_profile_update_does_not_increment_cache_generation(
    client,
    db_session,
    two_tenants_api_keys,
):
    tenant_a, raw_key_a, _, _ = two_tenants_api_keys

    created = client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_a},
        json=customer_payload(),
    )

    assert created.status_code == 201
    customer_id = created.json()["id"]

    db_session.refresh(tenant_a)
    generation_before = tenant_a.recommendation_cache_generation

    response = client.patch(
        f"/api/v1/customers/{customer_id}",
        headers={"X-API-Key": raw_key_a},
        json={"display_name": "Updated Customer"},
    )

    assert response.status_code == 200
    assert response.json()["display_name"] == "Updated Customer"

    db_session.refresh(tenant_a)

    assert (
        tenant_a.recommendation_cache_generation
        == generation_before
    )


def test_customer_unchanged_active_status_does_not_increment_cache_generation(
    client,
    db_session,
    two_tenants_api_keys,
):
    tenant_a, raw_key_a, _, _ = two_tenants_api_keys

    created = client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_a},
        json=customer_payload(),
    )

    assert created.status_code == 201
    customer_id = created.json()["id"]

    db_session.refresh(tenant_a)
    generation_before = tenant_a.recommendation_cache_generation

    response = client.patch(
        f"/api/v1/customers/{customer_id}",
        headers={"X-API-Key": raw_key_a},
        json={"is_active": True},
    )

    assert response.status_code == 200
    assert response.json()["is_active"] is True

    db_session.refresh(tenant_a)

    assert (
        tenant_a.recommendation_cache_generation
        == generation_before
    )


# --------------------------------------------------
# CUSTOMER FIELD-LENGTH VALIDATION
# --------------------------------------------------

def test_create_customer_accepts_maximum_field_lengths(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    payload = customer_payload("X" * 150)
    payload["email"] = ("a" * 308) + "@example.com"
    payload["display_name"] = "D" * 255

    response = client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_a},
        json=payload,
    )

    assert response.status_code == 201
    assert response.json()["external_id"] == "X" * 150
    assert len(response.json()["email"]) == 320
    assert len(response.json()["display_name"]) == 255


@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("external_id", "X" * 151, id="external-id-151"),
        pytest.param("email", "a" * 321, id="email-321"),
        pytest.param("display_name", "D" * 256, id="display-name-256"),
    ],
)
def test_create_customer_rejects_oversized_fields(
    client,
    db_session,
    two_tenants_api_keys,
    field,
    value,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    payload = customer_payload()
    payload[field] = value

    response = client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_a},
        json=payload,
    )

    assert response.status_code == 422
    assert db_session.query(Customer).count() == 0


def test_update_customer_accepts_maximum_optional_field_lengths(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    created = client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_a},
        json=customer_payload(),
    )

    assert created.status_code == 201

    customer_id = created.json()["id"]

    response = client.patch(
        f"/api/v1/customers/{customer_id}",
        headers={"X-API-Key": raw_key_a},
        json={
            "email": ("a" * 308) + "@example.com",
            "display_name": "D" * 255,
        },
    )

    assert response.status_code == 200
    assert len(response.json()["email"]) == 320
    assert len(response.json()["display_name"]) == 255


@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("email", "a" * 321, id="email-321"),
        pytest.param("display_name", "D" * 256, id="display-name-256"),
    ],
)
def test_update_customer_rejects_oversized_fields_without_modifying_customer(
    client,
    db_session,
    two_tenants_api_keys,
    field,
    value,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    created = client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_a},
        json=customer_payload(),
    )

    assert created.status_code == 201

    customer_id = UUID(created.json()["id"])

    response = client.patch(
        f"/api/v1/customers/{customer_id}",
        headers={"X-API-Key": raw_key_a},
        json={field: value},
    )

    assert response.status_code == 422

    stored_customer = db_session.get(Customer, customer_id)

    assert stored_customer is not None
    assert stored_customer.email == "customer@example.com"
    assert stored_customer.display_name == "Test Customer"


# --------------------------------------------------
# CUSTOMER FIELD-LENGTH VALIDATION
# --------------------------------------------------

def test_create_customer_accepts_maximum_field_lengths(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    payload = customer_payload("X" * 150)
    payload["email"] = ("a" * 308) + "@example.com"
    payload["display_name"] = "D" * 255

    response = client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_a},
        json=payload,
    )

    assert response.status_code == 201
    assert response.json()["external_id"] == "X" * 150
    assert len(response.json()["email"]) == 320
    assert len(response.json()["display_name"]) == 255


@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("external_id", "X" * 151, id="external-id-151"),
        pytest.param("email", "a" * 321, id="email-321"),
        pytest.param("display_name", "D" * 256, id="display-name-256"),
    ],
)
def test_create_customer_rejects_oversized_fields(
    client,
    db_session,
    two_tenants_api_keys,
    field,
    value,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    payload = customer_payload()
    payload[field] = value

    response = client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_a},
        json=payload,
    )

    assert response.status_code == 422
    assert db_session.query(Customer).count() == 0


def test_update_customer_accepts_maximum_optional_field_lengths(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    created = client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_a},
        json=customer_payload(),
    )

    assert created.status_code == 201

    customer_id = created.json()["id"]

    response = client.patch(
        f"/api/v1/customers/{customer_id}",
        headers={"X-API-Key": raw_key_a},
        json={
            "email": ("a" * 308) + "@example.com",
            "display_name": "D" * 255,
        },
    )

    assert response.status_code == 200
    assert len(response.json()["email"]) == 320
    assert len(response.json()["display_name"]) == 255


@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("email", "a" * 321, id="email-321"),
        pytest.param("display_name", "D" * 256, id="display-name-256"),
    ],
)
def test_update_customer_rejects_oversized_fields_without_modifying_customer(
    client,
    db_session,
    two_tenants_api_keys,
    field,
    value,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    created = client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": raw_key_a},
        json=customer_payload(),
    )

    assert created.status_code == 201

    customer_id = UUID(created.json()["id"])

    response = client.patch(
        f"/api/v1/customers/{customer_id}",
        headers={"X-API-Key": raw_key_a},
        json={field: value},
    )

    assert response.status_code == 422

    stored_customer = db_session.get(Customer, customer_id)

    assert stored_customer is not None
    assert stored_customer.email == "customer@example.com"
    assert stored_customer.display_name == "Test Customer"
