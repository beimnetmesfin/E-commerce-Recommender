
from decimal import Decimal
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
from bamo.database.models.product import Product
from bamo.database.models.event import Event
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


def product_payload(external_id="SKU-001"):
    return {
        "external_id": external_id,
        "title": "Test Product",
        "description": "Test description",
        "category": "Electronics",
        "subcategory": "Accessories",
        "price": "100.50",
        "currency": "ETB",
        "stock": 20,
    }


# --------------------------------------------------
# CREATE PRODUCT
# --------------------------------------------------

def test_create_product_returns_201(
    client,
    two_tenants_api_keys,
):
    tenant_a, raw_key_a, _, _ = two_tenants_api_keys

    response = client.post(
        "/api/v1/products/",
        headers={"X-API-Key": raw_key_a},
        json=product_payload(),
    )

    assert response.status_code == 201

    data = response.json()

    assert data["external_id"] == "SKU-001"
    assert data["title"] == "Test Product"
    assert data["tenant_id"] == str(tenant_a.id)


def test_create_duplicate_product_returns_409(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    client.post(
        "/api/v1/products/",
        headers={"X-API-Key": raw_key_a},
        json=product_payload(),
    )

    response = client.post(
        "/api/v1/products/",
        headers={"X-API-Key": raw_key_a},
        json=product_payload(),
    )

    assert response.status_code == 409


def test_same_external_id_allowed_for_different_tenants(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, raw_key_b = two_tenants_api_keys

    response_a = client.post(
        "/api/v1/products/",
        headers={"X-API-Key": raw_key_a},
        json=product_payload("SHARED-001"),
    )

    response_b = client.post(
        "/api/v1/products/",
        headers={"X-API-Key": raw_key_b},
        json=product_payload("SHARED-001"),
    )

    assert response_a.status_code == 201
    assert response_b.status_code == 201

    assert response_a.json()["tenant_id"] != response_b.json()["tenant_id"]


def test_create_product_rejects_tenant_id(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, tenant_b, _ = two_tenants_api_keys

    payload = product_payload()
    payload["tenant_id"] = str(tenant_b.id)

    response = client.post(
        "/api/v1/products/",
        headers={"X-API-Key": raw_key_a},
        json=payload,
    )

    assert response.status_code == 422


# --------------------------------------------------
# LIST PRODUCTS
# --------------------------------------------------

def test_list_products_returns_tenant_products(
    client,
    two_tenants_api_keys,
):
    tenant_a, raw_key_a, _, raw_key_b = two_tenants_api_keys

    client.post(
        "/api/v1/products/",
        headers={"X-API-Key": raw_key_a},
        json=product_payload("A-001"),
    )

    client.post(
        "/api/v1/products/",
        headers={"X-API-Key": raw_key_a},
        json=product_payload("A-002"),
    )

    client.post(
        "/api/v1/products/",
        headers={"X-API-Key": raw_key_b},
        json=product_payload("B-001"),
    )

    response = client.get(
        "/api/v1/products/",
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


def test_list_products_supports_pagination(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    for index in range(3):
        client.post(
            "/api/v1/products/",
            headers={"X-API-Key": raw_key_a},
            json=product_payload(f"SKU-{index}"),
        )

    response = client.get(
        "/api/v1/products/?limit=2&offset=1",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 200
    assert len(response.json()["items"]) == 2
    assert response.json()["total"] == 3


def test_list_products_supports_category_filter(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    client.post(
        "/api/v1/products/",
        headers={"X-API-Key": raw_key_a},
        json=product_payload("A-001"),
    )

    fashion_payload = product_payload("A-002")
    fashion_payload["category"] = "Fashion"

    client.post(
        "/api/v1/products/",
        headers={"X-API-Key": raw_key_a},
        json=fashion_payload,
    )

    response = client.get(
        "/api/v1/products/?category=Fashion",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 200
    assert len(response.json()["items"]) == 1
    assert response.json()["items"][0]["category"] == "Fashion"


def test_list_products_rejects_invalid_limit(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    response = client.get(
        "/api/v1/products/?limit=200",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 422


# --------------------------------------------------
# GET PRODUCT
# --------------------------------------------------

def test_get_product_returns_200(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    created = client.post(
        "/api/v1/products/",
        headers={"X-API-Key": raw_key_a},
        json=product_payload(),
    )

    product_id = created.json()["id"]

    response = client.get(
        f"/api/v1/products/{product_id}",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 200
    assert response.json()["id"] == product_id


def test_get_missing_product_returns_404(
    client,
    two_tenants_api_keys,
):
    import uuid

    _, raw_key_a, _, _ = two_tenants_api_keys

    response = client.get(
        f"/api/v1/products/{uuid.uuid4()}",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 404


def test_tenant_cannot_get_another_tenants_product(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, raw_key_b = two_tenants_api_keys

    created = client.post(
        "/api/v1/products/",
        headers={"X-API-Key": raw_key_b},
        json=product_payload(),
    )

    product_id = created.json()["id"]

    response = client.get(
        f"/api/v1/products/{product_id}",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 404


# --------------------------------------------------
# UPDATE PRODUCT
# --------------------------------------------------

def test_update_product_returns_200(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    created = client.post(
        "/api/v1/products/",
        headers={"X-API-Key": raw_key_a},
        json=product_payload(),
    )

    product_id = created.json()["id"]

    response = client.patch(
        f"/api/v1/products/{product_id}",
        headers={"X-API-Key": raw_key_a},
        json={
            "title": "Updated Product",
            "price": "250.00",
        },
    )

    assert response.status_code == 200
    assert response.json()["title"] == "Updated Product"
    assert Decimal(response.json()["price"]) == Decimal("250.00")


def test_deactivate_product_preserves_historical_events(
    client,
    db_session,
    two_tenants_api_keys,
):
    tenant_a, raw_key_a, _, _ = two_tenants_api_keys

    # Create a product.
    created = client.post(
        "/api/v1/products/",
        headers={"X-API-Key": raw_key_a},
        json=product_payload(),
    )

    assert created.status_code == 201

    product_id = UUID(created.json()["id"])

    # Record a historical event for the product.
    event = Event(
        tenant_id=tenant_a.id,
        product_id=product_id,
        event_type="purchase",
    )

    db_session.add(event)
    db_session.commit()

    event_id = event.id

    # Deactivate the product instead of deleting it.
    response = client.patch(
        f"/api/v1/products/{product_id}",
        headers={"X-API-Key": raw_key_a},
        json={"is_active": False},
    )

    assert response.status_code == 200
    assert response.json()["id"] == str(product_id)
    assert response.json()["is_active"] is False

    # Confirm the product still exists and is inactive.
    stored_product = db_session.get(Product, product_id)

    assert stored_product is not None
    assert stored_product.is_active is False

    # Confirm its historical event still exists.
    stored_event = db_session.get(Event, event_id)

    assert stored_event is not None
    assert stored_event.product_id == product_id
    assert stored_event.tenant_id == tenant_a.id


def test_tenant_cannot_update_another_tenants_product(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, raw_key_b = two_tenants_api_keys

    created = client.post(
        "/api/v1/products/",
        headers={"X-API-Key": raw_key_b},
        json=product_payload(),
    )

    product_id = created.json()["id"]

    response = client.patch(
        f"/api/v1/products/{product_id}",
        headers={"X-API-Key": raw_key_a},
        json={"title": "Unauthorized Update"},
    )

    assert response.status_code == 404


def test_update_product_rejects_tenant_id(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, tenant_b, _ = two_tenants_api_keys

    created = client.post(
        "/api/v1/products/",
        headers={"X-API-Key": raw_key_a},
        json=product_payload(),
    )

    product_id = created.json()["id"]

    response = client.patch(
        f"/api/v1/products/{product_id}",
        headers={"X-API-Key": raw_key_a},
        json={"tenant_id": str(tenant_b.id)},
    )

    assert response.status_code == 422


# --------------------------------------------------
# DELETE PRODUCT
# --------------------------------------------------

def test_delete_product_returns_204(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    created = client.post(
        "/api/v1/products/",
        headers={"X-API-Key": raw_key_a},
        json=product_payload(),
    )

    product_id = created.json()["id"]

    response = client.delete(
        f"/api/v1/products/{product_id}",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 204
    assert response.content == b""


def test_delete_product_with_recorded_events_returns_409(
    client,
    db_session,
    two_tenants_api_keys,
):
    tenant_a, raw_key_a, _, _ = two_tenants_api_keys

    # Create a product.
    created = client.post(
        "/api/v1/products/",
        headers={"X-API-Key": raw_key_a},
        json=product_payload(),
    )

    assert created.status_code == 201

    product_id = UUID(created.json()["id"])

    # Record an event for this product.
    event = Event(
        tenant_id=tenant_a.id,
        product_id=product_id,
        event_type="view",
    )

    db_session.add(event)
    db_session.commit()

    # Attempt to delete the product.
    response = client.delete(
        f"/api/v1/products/{product_id}",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 409
    assert "recorded events" in response.json()["detail"]

    # Confirm the product still exists.
    get_response = client.get(
        f"/api/v1/products/{product_id}",
        headers={"X-API-Key": raw_key_a},
    )

    assert get_response.status_code == 200
    assert get_response.json()["id"] == str(product_id)


def test_tenant_cannot_delete_another_tenants_product(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, raw_key_b = two_tenants_api_keys

    created = client.post(
        "/api/v1/products/",
        headers={"X-API-Key": raw_key_b},
        json=product_payload(),
    )

    product_id = created.json()["id"]

    response = client.delete(
        f"/api/v1/products/{product_id}",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 404


# --------------------------------------------------
# AUTHENTICATION
# --------------------------------------------------

def test_create_product_without_api_key_returns_401(client):
    response = client.post(
        "/api/v1/products/",
        json=product_payload(),
    )

    assert response.status_code == 401


def test_create_product_with_invalid_api_key_returns_401(client):
    response = client.post(
        "/api/v1/products/",
        headers={"X-API-Key": "invalid-key"},
        json=product_payload(),
    )

    assert response.status_code == 401
