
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
from bamo.database.models.customer import Customer
from bamo.authentication.api_keys import create_api_key
from bamo.recommendation.service import (
    RecommendationIndexNotReadyError,
    RecommendationProductNotFoundError,
    get_recommendation_service,
)


class FakeRecommendationService:
    def __init__(self, results=None):
        self.results = results or {}

        self.received_tenant_ids = []
        self.received_queries = []
        self.received_limits = []
        self.received_product_ids = []
        self.received_customer_ids = []
        self.received_min_supports = []

        self.similar_results = {}
        self.personalized_results = {}
        self.frequently_bought_together_results = {}
        self.cold_start_results = {}

        self.missing_product_ids = set()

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

    def retrieve_similar_products(
        self,
        db,
        tenant_id,
        product_id,
        limit=10,
    ):
        self.received_tenant_ids.append(tenant_id)
        self.received_product_ids.append(product_id)
        self.received_limits.append(limit)

        if self.raise_index_error:
            raise RecommendationIndexNotReadyError(
                "Index unavailable"
            )

        if product_id in self.missing_product_ids:
            raise RecommendationProductNotFoundError(
                "Product not found"
            )

        return self.similar_results.get(
            (tenant_id, product_id),
            [],
        )[:limit]

    def retrieve_personalized_products(
        self,
        db,
        tenant_id,
        customer_id,
        limit=10,
    ):
        self.received_tenant_ids.append(tenant_id)
        self.received_customer_ids.append(customer_id)
        self.received_limits.append(limit)

        if self.raise_index_error:
            raise RecommendationIndexNotReadyError(
                "Index unavailable"
            )

        return self.personalized_results.get(
            (tenant_id, customer_id),
            [],
        )[:limit]

    def retrieve_frequently_bought_together(
        self,
        db,
        tenant_id,
        product_id,
        limit=10,
        min_support=2,
    ):
        self.received_tenant_ids.append(tenant_id)
        self.received_product_ids.append(product_id)
        self.received_limits.append(limit)
        self.received_min_supports.append(min_support)

        # FBBT uses database order data, not the FAISS index.
        return self.frequently_bought_together_results.get(
            (tenant_id, product_id),
            [],
        )[:limit]

    def retrieve_cold_start_products(
        self,
        db,
        tenant_id,
        limit=10,
    ):
        self.received_tenant_ids.append(tenant_id)
        self.received_limits.append(limit)

        # Cold-start uses trending analytics and the active catalog,
        # not the FAISS vector index.
        return self.cold_start_results.get(
            tenant_id,
            [],
        )[:limit]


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


def create_customer(db_session, tenant_id, *, active=True):
    customer = Customer(
        tenant_id=tenant_id,
        external_id=str(uuid4()),
        email=f"{uuid4().hex}@example.com",
        display_name="Test Customer",
        is_active=active,
    )

    db_session.add(customer)
    db_session.flush()

    return customer


# ---------------------------------------------------------
# Semantic search API tests
# ---------------------------------------------------------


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


# ---------------------------------------------------------
# Similar products API tests
# ---------------------------------------------------------


def test_similar_products_returns_recommendations(
    client,
    db_session,
    two_tenants_api_keys,
    recommendation_service,
):
    tenant_a, raw_key_a, _, _ = two_tenants_api_keys

    source_product = create_product(
        db_session,
        tenant_a.id,
        "Wireless Headphones",
    )

    similar_product = create_product(
        db_session,
        tenant_a.id,
        "Bluetooth Earbuds",
    )

    recommendation_service.similar_results[
        (tenant_a.id, source_product.id)
    ] = [
        (similar_product, 0.92),
    ]

    response = client.get(
        f"/api/v1/recommendations/products/{source_product.id}/similar",
        params={"limit": 10},
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["product_id"] == str(source_product.id)
    assert data["total"] == 1
    assert len(data["items"]) == 1

    item = data["items"][0]

    assert item["product"]["id"] == str(similar_product.id)
    assert item["product"]["title"] == "Bluetooth Earbuds"
    assert item["product"]["tenant_id"] == str(tenant_a.id)
    assert item["score"] == pytest.approx(0.92)

    assert recommendation_service.received_tenant_ids == [
        tenant_a.id
    ]

    assert recommendation_service.received_product_ids == [
        source_product.id
    ]


def test_similar_products_uses_authenticated_tenant(
    client,
    db_session,
    two_tenants_api_keys,
    recommendation_service,
):
    tenant_a, raw_key_a, _, _ = two_tenants_api_keys

    product_a = create_product(
        db_session,
        tenant_a.id,
        "Tenant A Product",
    )

    recommendation_service.missing_product_ids.add(
        product_a.id
    )

    response = client.get(
        f"/api/v1/recommendations/products/{product_a.id}/similar",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Product not found."

    assert recommendation_service.received_tenant_ids == [
        tenant_a.id
    ]

    assert recommendation_service.received_product_ids == [
        product_a.id
    ]


def test_similar_products_rejects_another_tenants_product(
    client,
    db_session,
    two_tenants_api_keys,
    recommendation_service,
):
    tenant_a, raw_key_a, tenant_b, _ = two_tenants_api_keys

    product_b = create_product(
        db_session,
        tenant_b.id,
        "Tenant B Product",
    )

    response = client.get(
        f"/api/v1/recommendations/products/{product_b.id}/similar",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Product not found."

    assert recommendation_service.received_tenant_ids == []
    assert recommendation_service.received_product_ids == []


def test_similar_products_returns_404_when_source_is_not_found(
    client,
    two_tenants_api_keys,
    recommendation_service,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    product_id = uuid4()

    recommendation_service.missing_product_ids.add(product_id)

    response = client.get(
        f"/api/v1/recommendations/products/{product_id}/similar",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Product not found."


def test_similar_products_returns_503_when_index_is_unavailable(
    client,
    db_session,
    two_tenants_api_keys,
    recommendation_service,
):
    tenant_a, raw_key_a, _, _ = two_tenants_api_keys

    product_a = create_product(
        db_session,
        tenant_a.id,
        "Tenant A Product",
    )

    recommendation_service.raise_index_error = True

    response = client.get(
        f"/api/v1/recommendations/products/{product_a.id}/similar",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 503

    assert response.json()["detail"] == (
        "The recommendation index is not available yet."
    )

    assert recommendation_service.received_tenant_ids == [
        tenant_a.id
    ]

    assert recommendation_service.received_product_ids == [
        product_a.id
    ]


def test_similar_products_without_api_key_returns_401(client):
    response = client.get(
        f"/api/v1/recommendations/products/{uuid4()}/similar"
    )

    assert response.status_code == 401


@pytest.mark.parametrize(
    "limit",
    [0, 101],
)
def test_similar_products_rejects_invalid_limit(
    client,
    two_tenants_api_keys,
    recommendation_service,
    limit,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    response = client.get(
        f"/api/v1/recommendations/products/{uuid4()}/similar",
        params={"limit": limit},
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 422


def test_similar_products_rejects_invalid_product_id(
    client,
    two_tenants_api_keys,
    recommendation_service,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    response = client.get(
        "/api/v1/recommendations/products/not-a-uuid/similar",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 422


# ---------------------------------------------------------
# Personalized recommendations API tests
# ---------------------------------------------------------


def test_personalized_recommendations_returns_products(
    client,
    db_session,
    two_tenants_api_keys,
    recommendation_service,
):
    tenant_a, raw_key_a, _, _ = two_tenants_api_keys

    customer = create_customer(db_session, tenant_a.id)
    product = create_product(
        db_session,
        tenant_a.id,
        "Wireless Headphones",
    )

    recommendation_service.personalized_results[
        (tenant_a.id, customer.id)
    ] = [(product, 0.95)]

    response = client.get(
        f"/api/v1/recommendations/personalized/{customer.id}",
        params={"limit": 10},
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["customer_id"] == str(customer.id)
    assert data["total"] == 1
    assert data["items"][0]["product"]["id"] == str(product.id)
    assert data["items"][0]["score"] == pytest.approx(0.95)

    assert recommendation_service.received_tenant_ids == [
        tenant_a.id
    ]
    assert recommendation_service.received_customer_ids == [
        customer.id
    ]


def test_personalized_recommendations_uses_authenticated_tenant(
    client,
    db_session,
    two_tenants_api_keys,
    recommendation_service,
):
    tenant_a, raw_key_a, tenant_b, _ = two_tenants_api_keys

    customer_b = create_customer(db_session, tenant_b.id)

    response = client.get(
        f"/api/v1/recommendations/personalized/{customer_b.id}",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Customer not found."

    assert recommendation_service.received_customer_ids == []


def test_personalized_recommendations_returns_empty_list(
    client,
    db_session,
    two_tenants_api_keys,
    recommendation_service,
):
    tenant_a, raw_key_a, _, _ = two_tenants_api_keys

    customer = create_customer(db_session, tenant_a.id)

    response = client.get(
        f"/api/v1/recommendations/personalized/{customer.id}",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["customer_id"] == str(customer.id)
    assert data["total"] == 0
    assert data["items"] == []


def test_personalized_recommendations_returns_404_for_missing_customer(
    client,
    two_tenants_api_keys,
    recommendation_service,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    customer_id = uuid4()

    response = client.get(
        f"/api/v1/recommendations/personalized/{customer_id}",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Customer not found."
    assert recommendation_service.received_customer_ids == []


def test_personalized_recommendations_returns_503_when_index_unavailable(
    client,
    db_session,
    two_tenants_api_keys,
    recommendation_service,
):
    tenant_a, raw_key_a, _, _ = two_tenants_api_keys

    customer = create_customer(db_session, tenant_a.id)
    recommendation_service.raise_index_error = True

    response = client.get(
        f"/api/v1/recommendations/personalized/{customer.id}",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "The recommendation index is not available yet."
    )


def test_personalized_recommendations_requires_api_key(client):
    response = client.get(
        f"/api/v1/recommendations/personalized/{uuid4()}"
    )

    assert response.status_code == 401


@pytest.mark.parametrize("limit", [0, 101])
def test_personalized_recommendations_rejects_invalid_limit(
    client,
    two_tenants_api_keys,
    recommendation_service,
    limit,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    response = client.get(
        f"/api/v1/recommendations/personalized/{uuid4()}",
        params={"limit": limit},
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 422


def test_personalized_recommendations_rejects_invalid_customer_id(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    response = client.get(
        "/api/v1/recommendations/personalized/not-a-uuid",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 422


# ---------------------------------------------------------
# Frequently Bought Together API tests
# ---------------------------------------------------------


def test_frequently_bought_together_returns_recommendations(
    client,
    db_session,
    two_tenants_api_keys,
    recommendation_service,
):
    tenant_a, raw_key_a, _, _ = two_tenants_api_keys

    source_product = create_product(
        db_session,
        tenant_a.id,
        "Wireless Headphones",
    )

    companion_product = create_product(
        db_session,
        tenant_a.id,
        "Bluetooth Earbuds",
    )

    recommendation_service.frequently_bought_together_results[
        (tenant_a.id, source_product.id)
    ] = [
        (companion_product, 5),
    ]

    response = client.get(
        f"/api/v1/recommendations/products/"
        f"{source_product.id}/frequently-bought-together",
        params={
            "limit": 10,
            "min_support": 2,
        },
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["product_id"] == str(source_product.id)
    assert data["total"] == 1
    assert len(data["items"]) == 1

    item = data["items"][0]

    assert item["product"]["id"] == str(companion_product.id)
    assert item["product"]["title"] == "Bluetooth Earbuds"
    assert item["product"]["tenant_id"] == str(tenant_a.id)
    assert item["order_support"] == 5

    assert recommendation_service.received_tenant_ids == [
        tenant_a.id
    ]

    assert recommendation_service.received_product_ids == [
        source_product.id
    ]

    assert recommendation_service.received_limits == [10]
    assert recommendation_service.received_min_supports == [2]


def test_frequently_bought_together_uses_authenticated_tenant(
    client,
    db_session,
    two_tenants_api_keys,
    recommendation_service,
):
    tenant_a, raw_key_a, tenant_b, _ = two_tenants_api_keys

    product_b = create_product(
        db_session,
        tenant_b.id,
        "Tenant B Product",
    )

    response = client.get(
        f"/api/v1/recommendations/products/"
        f"{product_b.id}/frequently-bought-together",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Product not found."

    assert recommendation_service.received_tenant_ids == []
    assert recommendation_service.received_product_ids == []


def test_frequently_bought_together_returns_404_for_missing_product(
    client,
    two_tenants_api_keys,
    recommendation_service,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    product_id = uuid4()

    response = client.get(
        f"/api/v1/recommendations/products/"
        f"{product_id}/frequently-bought-together",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Product not found."

    assert recommendation_service.received_product_ids == []


def test_frequently_bought_together_returns_empty_results(
    client,
    db_session,
    two_tenants_api_keys,
    recommendation_service,
):
    tenant_a, raw_key_a, _, _ = two_tenants_api_keys

    source_product = create_product(
        db_session,
        tenant_a.id,
        "Wireless Headphones",
    )

    response = client.get(
        f"/api/v1/recommendations/products/"
        f"{source_product.id}/frequently-bought-together",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["product_id"] == str(source_product.id)
    assert data["total"] == 0
    assert data["items"] == []


def test_frequently_bought_together_works_when_index_unavailable(
    client,
    db_session,
    two_tenants_api_keys,
    recommendation_service,
):
    tenant_a, raw_key_a, _, _ = two_tenants_api_keys

    source_product = create_product(
        db_session,
        tenant_a.id,
        "Wireless Headphones",
    )

    recommendation_service.raise_index_error = True

    response = client.get(
        f"/api/v1/recommendations/products/"
        f"{source_product.id}/frequently-bought-together",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["product_id"] == str(source_product.id)
    assert data["total"] == 0
    assert data["items"] == []


def test_frequently_bought_together_requires_api_key(client):
    response = client.get(
        f"/api/v1/recommendations/products/"
        f"{uuid4()}/frequently-bought-together"
    )

    assert response.status_code == 401


@pytest.mark.parametrize(
    "params",
    [
        {"limit": 0},
        {"limit": 101},
        {"min_support": 0},
        {"min_support": -1},
    ],
)
def test_frequently_bought_together_rejects_invalid_parameters(
    client,
    two_tenants_api_keys,
    recommendation_service,
    params,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    response = client.get(
        f"/api/v1/recommendations/products/"
        f"{uuid4()}/frequently-bought-together",
        params=params,
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 422


def test_frequently_bought_together_rejects_invalid_product_id(
    client,
    two_tenants_api_keys,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    response = client.get(
        "/api/v1/recommendations/products/"
        "not-a-uuid/frequently-bought-together",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 422


# ---------------------------------------------------------
# Cold-start recommendations API tests
# ---------------------------------------------------------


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
        "Trending Headphones",
    )

    catalog_product = create_product(
        db_session,
        tenant_a.id,
        "New Bluetooth Speaker",
    )

    recommendation_service.cold_start_results[tenant_a.id] = [
        (trending_product, 15),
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
    assert data["items"][0]["score"] == 15

    assert data["items"][1]["product"]["id"] == str(
        catalog_product.id
    )
    assert data["items"][1]["score"] is None

    assert recommendation_service.received_tenant_ids == [
        tenant_a.id
    ]
    assert recommendation_service.received_limits == [10]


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

    recommendation_service.cold_start_results[tenant_a.id] = [
        (product_a, None),
    ]

    recommendation_service.cold_start_results[tenant_b.id] = [
        (product_b, None),
    ]

    response = client.get(
        "/api/v1/recommendations/cold-start",
        params={
            "limit": 10,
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
    assert data["items"][0]["product"]["tenant_id"] == str(
        tenant_a.id
    )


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


def test_cold_start_works_when_index_is_unavailable(
    client,
    db_session,
    two_tenants_api_keys,
    recommendation_service,
):
    tenant_a, raw_key_a, _, _ = two_tenants_api_keys

    product = create_product(
        db_session,
        tenant_a.id,
        "Catalog Product",
    )

    recommendation_service.cold_start_results[tenant_a.id] = [
        (product, None),
    ]

    recommendation_service.raise_index_error = True

    response = client.get(
        "/api/v1/recommendations/cold-start",
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 1
    assert data["items"][0]["product"]["id"] == str(product.id)
    assert data["items"][0]["score"] is None


def test_cold_start_requires_api_key(client):
    response = client.get(
        "/api/v1/recommendations/cold-start",
    )

    assert response.status_code == 401


@pytest.mark.parametrize(
    "limit",
    [0, 101],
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
