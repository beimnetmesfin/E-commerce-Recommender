
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.main import app
from bamo.database.base import Base
from bamo.database.session import get_db
from bamo.database.models.tenant import Tenant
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


def customer_payload(external_id="CUSTOMER-001"):
    return {
        "external_id": external_id,
        "email": "customer@example.com",
        "display_name": "Test Customer",
    }


def create_product(client, api_key, external_id="SKU-001"):
    response = client.post(
        "/api/v1/products/",
        headers={"X-API-Key": api_key},
        json=product_payload(external_id),
    )

    assert response.status_code == 201

    return response.json()


def create_customer(client, api_key, external_id="CUSTOMER-001"):
    response = client.post(
        "/api/v1/customers/",
        headers={"X-API-Key": api_key},
        json=customer_payload(external_id),
    )

    assert response.status_code == 201

    return response.json()


def event_payload(product_id, customer_id=None, event_type="view"):
    return {
        "product_id": product_id,
        "customer_id": customer_id,
        "event_type": event_type,
        "session_id": "SESSION-001",
        "event_metadata": {
            "source": "product_page",
            "device": "desktop",
        },
    }


# --------------------------------------------------
# CREATE EVENT
# --------------------------------------------------


def test_create_event_returns_201(
    client,
    two_tenants_api_keys,
):
    tenant_a, raw_key_a, _, _ = two_tenants_api_keys

    product = create_product(client, raw_key_a)
    customer = create_customer(client, raw_key_a)

    response = client.post(
        "/api/v1/events/",
        headers={"X-API-Key": raw_key_a},
        json=event_payload(
            product_id=product["id"],
            customer_id=customer["id"],
        ),
    )

    assert response.status_code == 201

    data = response.json()

    assert data["tenant_id"] == str(tenant_a.id)
    assert data["product_id"] == product["id"]
    assert data["customer_id"] == customer["id"]
    assert data["event_type"] == "view"
    assert data["session_id"] == "SESSION-001"
    assert data["event_metadata"]["source"] == "product_page"


@pytest.mark.parametrize(
    "event_type",
    ["view", "click", "like", "add_to_cart", "purchase"],
)
def test_create_event_accepts_all_supported_event_types(
    client,
    two_tenants_api_keys,
    event_type,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    product = create_product(client, raw_key_a)

    response = client.post(
        "/api/v1/events/",
        headers={"X-API-Key": raw_key_a},
        json=event_payload(
            product_id=product["id"],
            event_type=event_type,
        ),
    )

    assert response.status_code == 201
    assert response.json()["event_type"] == event_type


def test_create_guest_event_without_customer(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    product = create_product(client, raw_key_a)

    response = client.post(
        "/api/v1/events/",
        headers={"X-API-Key": raw_key_a},
        json=event_payload(product_id=product["id"]),
    )

    assert response.status_code == 201
    assert response.json()["customer_id"] is None


def test_create_event_rejects_tenant_id(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, tenant_b, _ = two_tenants_api_keys

    product = create_product(client, raw_key_a)

    payload = event_payload(product_id=product["id"])
    payload["tenant_id"] = str(tenant_b.id)

    response = client.post(
        "/api/v1/events/",
        headers={"X-API-Key": raw_key_a},
        json=payload,
    )

    assert response.status_code == 422


def test_create_event_rejects_invalid_event_type(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    product = create_product(client, raw_key_a)

    response = client.post(
        "/api/v1/events/",
        headers={"X-API-Key": raw_key_a},
        json=event_payload(
            product_id=product["id"],
            event_type="invalid_event",
        ),
    )

    assert response.status_code == 422


def test_create_event_with_missing_product_returns_404(
    client,
    two_tenants_api_keys,
):
    import uuid

    _, raw_key_a, _, _ = two_tenants_api_keys

    response = client.post(
        "/api/v1/events/",
        headers={"X-API-Key": raw_key_a},
        json=event_payload(product_id=str(uuid.uuid4())),
    )

    assert response.status_code == 404


def test_tenant_cannot_create_event_for_another_tenants_product(
    client,
    db_session,
    two_tenants_api_keys,
):
    tenant_a, raw_key_a, _, raw_key_b = two_tenants_api_keys

    product_b = create_product(client, raw_key_b)

    response = client.post(
        "/api/v1/events/",
        headers={"X-API-Key": raw_key_a},
        json=event_payload(product_id=product_b["id"]),
    )

    assert response.status_code == 404

    persisted_events = (
        db_session.query(Event)
        .filter(Event.tenant_id == tenant_a.id)
        .count()
    )

    assert persisted_events == 0


def test_tenant_cannot_create_event_for_another_tenants_customer(
    client,
    db_session,
    two_tenants_api_keys,
):
    tenant_a, raw_key_a, _, raw_key_b = two_tenants_api_keys

    product_a = create_product(client, raw_key_a)
    customer_b = create_customer(client, raw_key_b)

    response = client.post(
        "/api/v1/events/",
        headers={"X-API-Key": raw_key_a},
        json=event_payload(
            product_id=product_a["id"],
            customer_id=customer_b["id"],
        ),
    )

    assert response.status_code == 404

    persisted_events = (
        db_session.query(Event)
        .filter(Event.tenant_id == tenant_a.id)
        .count()
    )

    assert persisted_events == 0


# --------------------------------------------------
# LIST EVENTS
# --------------------------------------------------


def test_list_events_returns_tenant_events(
    client,
    two_tenants_api_keys,
):
    tenant_a, raw_key_a, _, raw_key_b = two_tenants_api_keys

    product_a = create_product(client, raw_key_a)
    product_b = create_product(client, raw_key_b)

    client.post(
        "/api/v1/events/",
        headers={"X-API-Key": raw_key_a},
        json=event_payload(product_id=product_a["id"]),
    )

    client.post(
        "/api/v1/events/",
        headers={"X-API-Key": raw_key_b},
        json=event_payload(
            product_id=product_b["id"],
            event_type="purchase",
        ),
    )

    response = client.get(
        "/api/v1/events/",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 1
    assert len(data["items"]) == 1

    assert all(
        item["tenant_id"] == str(tenant_a.id)
        for item in data["items"]
    )


def test_list_events_supports_pagination(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    product = create_product(client, raw_key_a)

    for event_type in ["view", "click", "like"]:
        response = client.post(
            "/api/v1/events/",
            headers={"X-API-Key": raw_key_a},
            json=event_payload(
                product_id=product["id"],
                event_type=event_type,
            ),
        )

        assert response.status_code == 201

    response = client.get(
        "/api/v1/events/?limit=2&offset=1",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 200
    assert len(response.json()["items"]) == 2
    assert response.json()["total"] == 3


def test_list_events_supports_event_type_filter(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    product = create_product(client, raw_key_a)

    for event_type in ["view", "click", "purchase"]:
        client.post(
            "/api/v1/events/",
            headers={"X-API-Key": raw_key_a},
            json=event_payload(
                product_id=product["id"],
                event_type=event_type,
            ),
        )

    response = client.get(
        "/api/v1/events/?event_type=purchase",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 200
    assert response.json()["total"] == 1
    assert response.json()["items"][0]["event_type"] == "purchase"


def test_list_events_supports_product_filter(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    product_a = create_product(client, raw_key_a, "SKU-A")
    product_b = create_product(client, raw_key_a, "SKU-B")

    for product in [product_a, product_b]:
        client.post(
            "/api/v1/events/",
            headers={"X-API-Key": raw_key_a},
            json=event_payload(product_id=product["id"]),
        )

    response = client.get(
        f"/api/v1/events/?product_id={product_a['id']}",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 200
    assert response.json()["total"] == 1
    assert response.json()["items"][0]["product_id"] == product_a["id"]


def test_list_events_with_foreign_tenant_product_filter_returns_empty(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, raw_key_b = two_tenants_api_keys

    product_a = create_product(client, raw_key_a, "FILTER-A")
    product_b = create_product(client, raw_key_b, "FILTER-B")

    event_a = client.post(
        "/api/v1/events/",
        headers={"X-API-Key": raw_key_a},
        json=event_payload(product_id=product_a["id"]),
    )

    event_b = client.post(
        "/api/v1/events/",
        headers={"X-API-Key": raw_key_b},
        json=event_payload(product_id=product_b["id"]),
    )

    assert event_a.status_code == 201
    assert event_b.status_code == 201

    response = client.get(
        f"/api/v1/events/?product_id={product_b['id']}",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 200
    assert response.json()["items"] == []
    assert response.json()["total"] == 0


def test_list_events_with_foreign_tenant_customer_filter_returns_empty(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, raw_key_b = two_tenants_api_keys

    product_a = create_product(client, raw_key_a, "CUSTOMER-FILTER-A")
    product_b = create_product(client, raw_key_b, "CUSTOMER-FILTER-B")
    customer_b = create_customer(client, raw_key_b, "FOREIGN-CUSTOMER")

    event_a = client.post(
        "/api/v1/events/",
        headers={"X-API-Key": raw_key_a},
        json=event_payload(product_id=product_a["id"]),
    )

    event_b = client.post(
        "/api/v1/events/",
        headers={"X-API-Key": raw_key_b},
        json=event_payload(
            product_id=product_b["id"],
            customer_id=customer_b["id"],
        ),
    )

    assert event_a.status_code == 201
    assert event_b.status_code == 201

    response = client.get(
        f"/api/v1/events/?customer_id={customer_b['id']}",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 200
    assert response.json()["items"] == []
    assert response.json()["total"] == 0


def test_list_events_rejects_invalid_limit(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    response = client.get(
        "/api/v1/events/?limit=200",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 422


# --------------------------------------------------
# GET EVENT
# --------------------------------------------------


def test_get_event_returns_200(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    product = create_product(client, raw_key_a)

    created = client.post(
        "/api/v1/events/",
        headers={"X-API-Key": raw_key_a},
        json=event_payload(product_id=product["id"]),
    )

    event_id = created.json()["id"]

    response = client.get(
        f"/api/v1/events/{event_id}",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 200
    assert response.json()["id"] == event_id


def test_get_missing_event_returns_404(
    client,
    two_tenants_api_keys,
):
    import uuid

    _, raw_key_a, _, _ = two_tenants_api_keys

    response = client.get(
        f"/api/v1/events/{uuid.uuid4()}",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 404


def test_tenant_cannot_get_another_tenants_event(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, raw_key_b = two_tenants_api_keys

    product_b = create_product(client, raw_key_b)

    created = client.post(
        "/api/v1/events/",
        headers={"X-API-Key": raw_key_b},
        json=event_payload(product_id=product_b["id"]),
    )

    event_id = created.json()["id"]

    response = client.get(
        f"/api/v1/events/{event_id}",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 404


# --------------------------------------------------
# AUTHENTICATION
# --------------------------------------------------


def test_create_event_without_api_key_returns_401(client):
    response = client.post(
        "/api/v1/events/",
        json={},
    )

    assert response.status_code == 401


def test_create_event_with_invalid_api_key_returns_401(client):
    response = client.post(
        "/api/v1/events/",
        headers={"X-API-Key": "invalid-key"},
        json={},
    )

    assert response.status_code == 401


def test_list_events_without_api_key_returns_401(client):
    response = client.get("/api/v1/events/")

    assert response.status_code == 401


# --------------------------------------------------
# CACHE GENERATION
# --------------------------------------------------


def test_event_creation_increments_only_owning_tenant_generation(
    client,
    db_session,
    two_tenants_api_keys,
):
    tenant_a, raw_key_a, tenant_b, _ = two_tenants_api_keys

    product = create_product(client, raw_key_a)

    db_session.refresh(tenant_a)
    db_session.refresh(tenant_b)

    generation_before = tenant_a.recommendation_cache_generation
    other_generation_before = tenant_b.recommendation_cache_generation

    response = client.post(
        "/api/v1/events/",
        headers={"X-API-Key": raw_key_a},
        json=event_payload(product_id=product["id"]),
    )

    assert response.status_code == 201
    assert response.json()["event_type"] == "view"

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


# --------------------------------------------------
# INPUT VALIDATION
# --------------------------------------------------


def test_create_event_rejects_timezone_naive_occurred_at(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    product = create_product(client, raw_key_a)

    payload = event_payload(product_id=product["id"])
    payload["occurred_at"] = "2026-12-14T12:00:00"

    response = client.post(
        "/api/v1/events/",
        headers={"X-API-Key": raw_key_a},
        json=payload,
    )

    assert response.status_code == 422


def test_create_event_accepts_timezone_aware_occurred_at(
    client,
    two_tenants_api_keys,
):
    from datetime import datetime, timezone

    _, raw_key_a, _, _ = two_tenants_api_keys

    product = create_product(client, raw_key_a)

    payload = event_payload(product_id=product["id"])
    payload["occurred_at"] = datetime.now(timezone.utc).isoformat()

    response = client.post(
        "/api/v1/events/",
        headers={"X-API-Key": raw_key_a},
        json=payload,
    )

    assert response.status_code == 201
    assert response.json()["occurred_at"] is not None


def test_create_event_rejects_oversized_metadata(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    product = create_product(client, raw_key_a)

    payload = event_payload(product_id=product["id"])
    payload["event_metadata"] = {
        "payload": "x" * (16 * 1024),
    }

    response = client.post(
        "/api/v1/events/",
        headers={"X-API-Key": raw_key_a},
        json=payload,
    )

    assert response.status_code == 422


def test_create_event_rejects_excessively_nested_metadata(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    product = create_product(client, raw_key_a)

    metadata = {}
    current = metadata

    for _ in range(8):
        current["nested"] = {}
        current = current["nested"]

    current["value"] = "too_deep"

    payload = event_payload(product_id=product["id"])
    payload["event_metadata"] = metadata

    response = client.post(
        "/api/v1/events/",
        headers={"X-API-Key": raw_key_a},
        json=payload,
    )

    assert response.status_code == 422


def test_create_event_accepts_valid_nested_metadata(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    product = create_product(client, raw_key_a)

    payload = event_payload(product_id=product["id"])
    payload["event_metadata"] = {
        "source": "demo_store",
        "interaction": {
            "page": "product_detail",
            "device": "desktop",
        },
    }

    response = client.post(
        "/api/v1/events/",
        headers={"X-API-Key": raw_key_a},
        json=payload,
    )

    assert response.status_code == 201
    assert response.json()["event_metadata"]["interaction"]["page"] == (
        "product_detail"
    )


def test_event_schema_rejects_non_finite_metadata_numbers():
    from uuid import uuid4

    from pydantic import ValidationError

    from bamo.events.schemas import EventCreateRequest

    try:
        EventCreateRequest(
            product_id=uuid4(),
            event_type="view",
            event_metadata={"score": float("nan")},
        )
    except ValidationError:
        pass
    else:
        raise AssertionError(
            "Non-finite metadata numbers should be rejected."
        )
