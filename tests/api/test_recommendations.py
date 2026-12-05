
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
from bamo.recommendation.service import (
    RecommendationIndexNotReadyError,
    get_recommendation_service,
)


class FakeRecommendationService:
    def __init__(self, results=None):
        self.results = results or {}
        self.received_tenant_ids = []
        self.received_queries = []
        self.received_limits = []
        self.raise_index_error = False

    def retrieve_candidates(
        self,
        db,
        tenant_id,
        query,
        limit=10,
    ):
        self.received_tenant_ids.append(tenant_id)
        self.received_queries.append(query)
        self.received_limits.append(limit)

        if self.raise_index_error:
            raise RecommendationIndexNotReadyError(
                "Index unavailable"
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
    fake_service = FakeRecommendationService()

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


def test_search_returns_recommendations(
    client,
    db_session,
    two_tenants_api_keys,
    recommendation_service,
):
    tenant_a, raw_key_a, _, _ = two_tenants_api_keys

    product = create_product(
        db_session,
        tenant_a.id,
        "Wireless Headphones",
    )

    recommendation_service.results[tenant_a.id] = [
        (product, 0.95),
    ]

    response = client.get(
        "/api/v1/recommendations/search",
        params={
            "query": "wireless headphones",
            "limit": 10,
        },
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["query"] == "wireless headphones"
    assert data["total"] == 1
    assert len(data["items"]) == 1

    item = data["items"][0]

    assert item["product"]["id"] == str(product.id)
    assert item["product"]["title"] == "Wireless Headphones"
    assert item["product"]["tenant_id"] == str(tenant_a.id)
    assert item["score"] == pytest.approx(0.95)


def test_search_uses_authenticated_tenant(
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
        (product_a, 0.95),
    ]

    recommendation_service.results[tenant_b.id] = [
        (product_b, 0.99),
    ]

    response = client.get(
        "/api/v1/recommendations/search",
        params={
            "query": "electronics",
            "tenant_id": str(tenant_b.id),
        },
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 200

    data = response.json()

    assert recommendation_service.received_tenant_ids == [
        tenant_a.id
    ]

    assert data["total"] == 1
    assert data["items"][0]["product"]["id"] == str(product_a.id)
    assert data["items"][0]["product"]["tenant_id"] == str(tenant_a.id)


def test_search_without_api_key_returns_401(client):
    response = client.get(
        "/api/v1/recommendations/search",
        params={"query": "electronics"},
    )

    assert response.status_code == 401


def test_search_with_invalid_api_key_returns_401(client):
    response = client.get(
        "/api/v1/recommendations/search",
        params={"query": "electronics"},
        headers={"X-API-Key": "invalid-key"},
    )

    assert response.status_code == 401


def test_search_returns_503_when_index_is_unavailable(
    client,
    two_tenants_api_keys,
    recommendation_service,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    recommendation_service.raise_index_error = True

    response = client.get(
        "/api/v1/recommendations/search",
        params={"query": "electronics"},
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 503

    assert response.json()["detail"] == (
        "The recommendation index is not available yet."
    )


@pytest.mark.parametrize(
    "params",
    [
        {"query": ""},
        {"query": "electronics", "limit": 0},
        {"query": "electronics", "limit": 101},
    ],
)
def test_search_rejects_invalid_parameters(
    client,
    two_tenants_api_keys,
    recommendation_service,
    params,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    response = client.get(
        "/api/v1/recommendations/search",
        params=params,
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 422
