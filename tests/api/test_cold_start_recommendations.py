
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
from bamo.database.models.product import Product
from bamo.authentication.api_keys import create_api_key
from bamo.recommendation.service import get_recommendation_service


class FakeColdStartRecommendationService:
    def __init__(self):
        self.results = {}
        self.calls = []

    def retrieve_cold_start_products(
        self,
        db,
        tenant_id,
        limit=10,
    ):
        self.calls.append(
            {
                "db": db,
                "tenant_id": tenant_id,
                "limit": limit,
            }
        )

        return self.results.get(tenant_id, [])[:limit]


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
        slug=f"electronics-{uuid4().hex[:8]}",
    )

    tenant_b = Tenant(
        name="Fashion Store",
        slug=f"fashion-{uuid4().hex[:8]}",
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
def recommendation_service(client):
    fake_service = FakeColdStartRecommendationService()

    app.dependency_overrides[
        get_recommendation_service
    ] = lambda: fake_service

    return fake_service


def create_product(db_session, tenant_id, title="Test Product"):
    product = Product(
        tenant_id=tenant_id,
        external_id=str(uuid4()),
        title=title,
        description="Test description",
        category="Electronics",
        subcategory="Accessories",
        price=100,
        currency="ETB",
        stock=10,
        is_active=True,
    )

    db_session.add(product)
    db_session.flush()

    return product


def test_cold_start_returns_trending_and_catalog_products(
    client,
    db_session,
    two_tenants_api_keys,
    recommendation_service,
):
    tenant_a, raw_key_a, _, _ = two_tenants_api_keys

    trending_product = create_product(
        db_session,
        tenant_a.id,
        "Trending Product",
    )

    catalog_product = create_product(
        db_session,
        tenant_a.id,
        "New Catalog Product",
    )

    recommendation_service.results[tenant_a.id] = [
        (trending_product, 25),
        (catalog_product, None),
    ]

    response = client.get(
        "/api/v1/recommendations/cold-start",
        params={"limit": 10},
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 2
    assert len(data["items"]) == 2

    assert data["items"][0]["product"]["id"] == str(
        trending_product.id
    )
    assert data["items"][0]["score"] == 25

    assert data["items"][1]["product"]["id"] == str(
        catalog_product.id
    )
    assert data["items"][1]["score"] is None

    assert len(recommendation_service.calls) == 1

    call = recommendation_service.calls[0]

    assert call["db"] is db_session
    assert call["tenant_id"] == tenant_a.id
    assert call["limit"] == 10


def test_cold_start_uses_authenticated_tenant(
    client,
    db_session,
    two_tenants_api_keys,
    recommendation_service,
):
    tenant_a, raw_key_a, tenant_b, _ = two_tenants_api_keys

    product_a = create_product(
        db_session,
        tenant_a.id,
        "Tenant A Product",
    )

    product_b = create_product(
        db_session,
        tenant_b.id,
        "Tenant B Product",
    )

    recommendation_service.results[tenant_a.id] = [
        (product_a, 10),
    ]

    recommendation_service.results[tenant_b.id] = [
        (product_b, 20),
    ]

    response = client.get(
        "/api/v1/recommendations/cold-start",
        params={"tenant_id": str(tenant_b.id)},
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 1
    assert data["items"][0]["product"]["id"] == str(product_a.id)
    assert data["items"][0]["product"]["tenant_id"] == str(tenant_a.id)

    assert recommendation_service.calls[0]["tenant_id"] == tenant_a.id


def test_cold_start_returns_empty_results(
    client,
    two_tenants_api_keys,
    recommendation_service,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    response = client.get(
        "/api/v1/recommendations/cold-start",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 0
    assert data["items"] == []


def test_cold_start_requires_api_key(client):
    response = client.get(
        "/api/v1/recommendations/cold-start",
    )

    assert response.status_code == 401


def test_cold_start_rejects_invalid_api_key(client):
    response = client.get(
        "/api/v1/recommendations/cold-start",
        headers={"X-API-Key": "invalid-key"},
    )

    assert response.status_code == 401


@pytest.mark.parametrize(
    "limit",
    [0, 101, -1],
)
def test_cold_start_rejects_invalid_limit(
    client,
    two_tenants_api_keys,
    recommendation_service,
    limit,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    response = client.get(
        "/api/v1/recommendations/cold-start",
        params={"limit": limit},
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 422
    assert recommendation_service.calls == []
