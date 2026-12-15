from datetime import datetime, timezone
from decimal import Decimal
from uuid import uuid4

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
from bamo.database.models.product import Product
from bamo.database.models.order import Order
from bamo.database.models.order_item import OrderItem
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


@pytest.fixture
def tenant_data(db_session, two_tenants_api_keys):
    tenant_a, _, tenant_b, _ = two_tenants_api_keys

    customer_a = Customer(
        tenant_id=tenant_a.id,
        external_id="CUSTOMER-A-001",
        email="customer-a@example.com",
        display_name="Customer A",
        is_active=True,
    )

    customer_b = Customer(
        tenant_id=tenant_b.id,
        external_id="CUSTOMER-B-001",
        email="customer-b@example.com",
        display_name="Customer B",
        is_active=True,
    )

    products_a = [
        Product(
            tenant_id=tenant_a.id,
            external_id="PRODUCT-001",
            title="Laptop",
            description="Test laptop",
            category="Electronics",
            price=Decimal("20.00"),
            currency="USD",
            stock=10,
            is_active=True,
        ),
        Product(
            tenant_id=tenant_a.id,
            external_id="PRODUCT-002",
            title="Keyboard",
            description="Test keyboard",
            category="Electronics",
            price=Decimal("30.00"),
            currency="USD",
            stock=10,
            is_active=True,
        ),
    ]

    products_b = [
        Product(
            tenant_id=tenant_b.id,
            external_id="PRODUCT-001",
            title="Fashion Product",
            description="Test fashion product",
            category="Fashion",
            price=Decimal("20.00"),
            currency="USD",
            stock=10,
            is_active=True,
        ),
    ]

    db_session.add_all(
        [
            customer_a,
            customer_b,
            *products_a,
            *products_b,
        ]
    )
    db_session.commit()

    return {
        "customer_a": customer_a,
        "customer_b": customer_b,
        "products_a": products_a,
        "products_b": products_b,
    }


def order_payload(
    external_id="ORDER-001",
    customer_external_id="CUSTOMER-A-001",
):
    return {
        "external_id": external_id,
        "customer_external_id": customer_external_id,
        "status": "pending",
        "currency": "USD",
        "subtotal": "50.00",
        "discount_total": "0.00",
        "tax_total": "0.00",
        "shipping_total": "0.00",
        "grand_total": "50.00",
        "ordered_at": datetime.now(timezone.utc).isoformat(),
        "items": [
            {
                "product_external_id": "PRODUCT-001",
                "sku": "LAPTOP-001",
                "quantity": 1,
                "unit_price": "20.00",
                "discount_total": "0.00",
            },
            {
                "product_external_id": "PRODUCT-002",
                "sku": "KEYBOARD-001",
                "quantity": 1,
                "unit_price": "30.00",
                "discount_total": "0.00",
            },
        ],
    }


def tenant_a_headers(raw_key):
    return {"X-API-Key": raw_key}


def single_product_order_payload(
    external_id="ORDER-B-001",
    customer_external_id="CUSTOMER-B-001",
):
    payload = order_payload(
        external_id=external_id,
        customer_external_id=customer_external_id,
    )

    payload["subtotal"] = "20.00"
    payload["grand_total"] = "20.00"
    payload["items"] = [
        {
            "product_external_id": "PRODUCT-001",
            "sku": "FASHION-001",
            "quantity": 1,
            "unit_price": "20.00",
            "discount_total": "0.00",
        }
    ]

    return payload


# --------------------------------------------------
# CREATE ORDER
# --------------------------------------------------

def test_create_order_returns_201(
    client,
    two_tenants_api_keys,
    tenant_data,
):
    tenant_a, raw_key_a, _, _ = two_tenants_api_keys

    response = client.post(
        "/api/v1/orders/",
        headers=tenant_a_headers(raw_key_a),
        json=order_payload(),
    )

    assert response.status_code == 201

    data = response.json()

    assert data["external_id"] == "ORDER-001"
    assert data["tenant_id"] == str(tenant_a.id)
    assert data["customer_id"] == str(
        tenant_data["customer_a"].id
    )
    assert data["status"] == "pending"
    assert data["currency"] == "USD"
    assert len(data["items"]) == 2

    assert {
        item["external_product_id"]
        for item in data["items"]
    } == {"PRODUCT-001", "PRODUCT-002"}


def test_create_guest_order_returns_201(
    client,
    two_tenants_api_keys,
    tenant_data,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    payload = order_payload()
    payload["customer_external_id"] = None

    response = client.post(
        "/api/v1/orders/",
        headers=tenant_a_headers(raw_key_a),
        json=payload,
    )

    assert response.status_code == 201
    assert response.json()["customer_id"] is None
    assert len(response.json()["items"]) == 2


def test_create_duplicate_order_returns_409(
    client,
    two_tenants_api_keys,
    tenant_data,
):
    _, raw_key_a, _, _ = two_tenants_api_keys
    headers = tenant_a_headers(raw_key_a)

    first_response = client.post(
        "/api/v1/orders/",
        headers=headers,
        json=order_payload(),
    )

    second_response = client.post(
        "/api/v1/orders/",
        headers=headers,
        json=order_payload(),
    )

    assert first_response.status_code == 201
    assert second_response.status_code == 409


def test_same_external_order_id_allowed_for_different_tenants(
    client,
    two_tenants_api_keys,
    tenant_data,
):
    _, raw_key_a, _, raw_key_b = two_tenants_api_keys

    response_a = client.post(
        "/api/v1/orders/",
        headers=tenant_a_headers(raw_key_a),
        json=order_payload(
            external_id="SHARED-ORDER-001",
        ),
    )

    response_b = client.post(
        "/api/v1/orders/",
        headers=tenant_a_headers(raw_key_b),
        json=single_product_order_payload(
            external_id="SHARED-ORDER-001",
        ),
    )

    assert response_a.status_code == 201
    assert response_b.status_code == 201

    assert (
        response_a.json()["tenant_id"]
        != response_b.json()["tenant_id"]
    )


def test_create_order_with_missing_customer_returns_404(
    client,
    two_tenants_api_keys,
    tenant_data,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    response = client.post(
        "/api/v1/orders/",
        headers=tenant_a_headers(raw_key_a),
        json=order_payload(
            customer_external_id="UNKNOWN-CUSTOMER",
        ),
    )

    assert response.status_code == 404


def test_create_order_with_missing_product_returns_404(
    client,
    two_tenants_api_keys,
    tenant_data,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    payload = order_payload()
    payload["items"][1]["product_external_id"] = "UNKNOWN-PRODUCT"

    response = client.post(
        "/api/v1/orders/",
        headers=tenant_a_headers(raw_key_a),
        json=payload,
    )

    assert response.status_code == 404


def test_create_order_rejects_customer_from_another_tenant(
    client,
    db_session,
    two_tenants_api_keys,
    tenant_data,
):
    tenant_a, raw_key_a, _, _ = two_tenants_api_keys

    response = client.post(
        "/api/v1/orders/",
        headers=tenant_a_headers(raw_key_a),
        json=order_payload(
            customer_external_id="CUSTOMER-B-001",
        ),
    )

    assert response.status_code == 404
    assert response.json() == {
        "detail": "Customer not found."
    }
    assert "CUSTOMER-B-001" not in response.text

    persisted_orders = (
        db_session.query(Order)
        .filter(Order.tenant_id == tenant_a.id)
        .count()
    )

    persisted_items = (
        db_session.query(OrderItem)
        .filter(OrderItem.tenant_id == tenant_a.id)
        .count()
    )

    assert persisted_orders == 0
    assert persisted_items == 0


def test_create_order_rejects_product_from_another_tenant(
    client,
    db_session,
    two_tenants_api_keys,
    tenant_data,
):
    tenant_a, raw_key_a, _, _ = two_tenants_api_keys

    payload = order_payload()
    payload["items"][1]["product_external_id"] = "PRODUCT-B-ONLY"

    response = client.post(
        "/api/v1/orders/",
        headers=tenant_a_headers(raw_key_a),
        json=payload,
    )

    assert response.status_code == 404
    assert response.json() == {
        "detail": "One or more products were not found."
    }
    assert "PRODUCT-B-ONLY" not in response.text

    persisted_orders = (
        db_session.query(Order)
        .filter(Order.tenant_id == tenant_a.id)
        .count()
    )

    persisted_items = (
        db_session.query(OrderItem)
        .filter(OrderItem.tenant_id == tenant_a.id)
        .count()
    )

    assert persisted_orders == 0
    assert persisted_items == 0


def test_create_order_rejects_invalid_total(
    client,
    two_tenants_api_keys,
    tenant_data,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    payload = order_payload()
    payload["grand_total"] = "100.00"

    response = client.post(
        "/api/v1/orders/",
        headers=tenant_a_headers(raw_key_a),
        json=payload,
    )

    assert response.status_code == 422


def test_create_order_rejects_discount_exceeding_subtotal(
    client,
    two_tenants_api_keys,
    tenant_data,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    payload = order_payload()
    payload["discount_total"] = "60.00"
    payload["tax_total"] = "10.00"
    payload["grand_total"] = "0.00"

    response = client.post(
        "/api/v1/orders/",
        headers=tenant_a_headers(raw_key_a),
        json=payload,
    )

    assert response.status_code == 422


def test_create_order_rejects_empty_items(
    client,
    two_tenants_api_keys,
    tenant_data,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    payload = order_payload()
    payload["items"] = []

    response = client.post(
        "/api/v1/orders/",
        headers=tenant_a_headers(raw_key_a),
        json=payload,
    )

    assert response.status_code == 422


# --------------------------------------------------
# GET ORDER
# --------------------------------------------------

def test_get_order_returns_200(
    client,
    two_tenants_api_keys,
    tenant_data,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    created = client.post(
        "/api/v1/orders/",
        headers=tenant_a_headers(raw_key_a),
        json=order_payload(),
    )

    order_id = created.json()["id"]

    response = client.get(
        f"/api/v1/orders/{order_id}",
        headers=tenant_a_headers(raw_key_a),
    )

    assert response.status_code == 200
    assert response.json()["id"] == order_id
    assert len(response.json()["items"]) == 2


def test_get_missing_order_returns_404(
    client,
    two_tenants_api_keys,
    tenant_data,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    response = client.get(
        f"/api/v1/orders/{uuid4()}",
        headers=tenant_a_headers(raw_key_a),
    )

    assert response.status_code == 404


def test_tenant_cannot_get_another_tenants_order(
    client,
    two_tenants_api_keys,
    tenant_data,
):
    _, raw_key_a, _, raw_key_b = two_tenants_api_keys

    created = client.post(
        "/api/v1/orders/",
        headers=tenant_a_headers(raw_key_b),
        json=single_product_order_payload(),
    )

    assert created.status_code == 201

    order_id = created.json()["id"]

    response = client.get(
        f"/api/v1/orders/{order_id}",
        headers=tenant_a_headers(raw_key_a),
    )

    assert response.status_code == 404


# --------------------------------------------------
# LIST ORDERS
# --------------------------------------------------

def test_list_orders_returns_tenant_orders(
    client,
    two_tenants_api_keys,
    tenant_data,
):
    _, raw_key_a, _, raw_key_b = two_tenants_api_keys

    client.post(
        "/api/v1/orders/",
        headers=tenant_a_headers(raw_key_a),
        json=order_payload("ORDER-A-001"),
    )

    client.post(
        "/api/v1/orders/",
        headers=tenant_a_headers(raw_key_a),
        json=order_payload("ORDER-A-002"),
    )

    client.post(
        "/api/v1/orders/",
        headers=tenant_a_headers(raw_key_b),
        json=single_product_order_payload("ORDER-B-001"),
    )

    response = client.get(
        "/api/v1/orders/",
        headers=tenant_a_headers(raw_key_a),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 2
    assert len(data["items"]) == 2

    assert all(
        item["tenant_id"] == str(
            two_tenants_api_keys[0].id
        )
        for item in data["items"]
    )


def test_list_orders_supports_pagination(
    client,
    two_tenants_api_keys,
    tenant_data,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    for index in range(3):
        response = client.post(
            "/api/v1/orders/",
            headers=tenant_a_headers(raw_key_a),
            json=order_payload(f"ORDER-{index}"),
        )

        assert response.status_code == 201

    response = client.get(
        "/api/v1/orders/?limit=2&offset=1",
        headers=tenant_a_headers(raw_key_a),
    )

    assert response.status_code == 200
    assert len(response.json()["items"]) == 2
    assert response.json()["total"] == 3


def test_list_orders_supports_status_filter(
    client,
    two_tenants_api_keys,
    tenant_data,
):
    _, raw_key_a, _, _ = two_tenants_api_keys
    headers = tenant_a_headers(raw_key_a)

    pending_response = client.post(
        "/api/v1/orders/",
        headers=headers,
        json=order_payload("PENDING-001"),
    )

    paid_payload = order_payload("PAID-001")
    paid_payload["status"] = "paid"
    paid_payload["paid_at"] = datetime.now(
        timezone.utc
    ).isoformat()

    paid_response = client.post(
        "/api/v1/orders/",
        headers=headers,
        json=paid_payload,
    )

    assert pending_response.status_code == 201
    assert paid_response.status_code == 201

    response = client.get(
        "/api/v1/orders/?status=paid",
        headers=headers,
    )

    assert response.status_code == 200
    assert response.json()["total"] == 1
    assert all(
        item["status"] == "paid"
        for item in response.json()["items"]
    )


def test_list_orders_rejects_invalid_limit(
    client,
    two_tenants_api_keys,
    tenant_data,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    response = client.get(
        "/api/v1/orders/?limit=200",
        headers=tenant_a_headers(raw_key_a),
    )

    assert response.status_code == 422


def test_list_orders_rejects_invalid_status(
    client,
    two_tenants_api_keys,
    tenant_data,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    response = client.get(
        "/api/v1/orders/?status=unknown",
        headers=tenant_a_headers(raw_key_a),
    )

    assert response.status_code == 422


# --------------------------------------------------
# AUTHENTICATION
# --------------------------------------------------

def test_create_order_without_api_key_returns_401(client):
    response = client.post(
        "/api/v1/orders/",
        json=order_payload(),
    )

    assert response.status_code == 401


def test_create_order_with_invalid_api_key_returns_401(client):
    response = client.post(
        "/api/v1/orders/",
        headers={"X-API-Key": "invalid-key"},
        json=order_payload(),
    )

    assert response.status_code == 401


def test_order_creation_increments_only_owning_tenant_generation(
    client,
    db_session,
    two_tenants_api_keys,
    tenant_data,
):
    tenant_a, raw_key_a, tenant_b, _ = two_tenants_api_keys

    db_session.refresh(tenant_a)
    db_session.refresh(tenant_b)

    generation_before = tenant_a.recommendation_cache_generation
    other_generation_before = tenant_b.recommendation_cache_generation

    response = client.post(
        "/api/v1/orders/",
        headers=tenant_a_headers(raw_key_a),
        json=order_payload(),
    )

    assert response.status_code == 201
    assert response.json()["external_id"] == "ORDER-001"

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