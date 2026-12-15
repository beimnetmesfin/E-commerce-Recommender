
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from redis.exceptions import RedisError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.authentication.api_keys import create_api_key
from bamo.caching.generation import (
    bump_recommendation_cache_generation,
)
from bamo.database.base import Base
from bamo.database.models.customer import Customer
from bamo.database.models.product import Product
from bamo.database.models.tenant import Tenant
from bamo.database.session import get_db
from bamo.main import app
from bamo.recommendation.service import get_recommendation_service


class FakeRedis:
    def __init__(self):
        self.data = {}
        self.expirations = {}
        self.get_calls = []
        self.set_calls = []
        self.fail_reads = False
        self.fail_writes = False

    def get(self, key):
        self.get_calls.append(key)

        if self.fail_reads:
            raise RedisError("Simulated Redis read failure.")

        return self.data.get(key)

    def set(self, key, value, ex=None):
        self.set_calls.append(
            {"key": key, "value": value, "ex": ex}
        )

        if self.fail_writes:
            raise RedisError("Simulated Redis write failure.")

        self.data[key] = value
        self.expirations[key] = ex
        return True


class FakeRecommendationService:
    def __init__(self):
        self.calls = []

    def _record(self, method, **kwargs):
        self.calls.append(
            {"method": method, **kwargs}
        )
        return []

    def retrieve_candidates(self, **kwargs):
        return self._record("search", **kwargs)

    def retrieve_similar_products(self, **kwargs):
        return self._record("similar_products", **kwargs)

    def retrieve_frequently_bought_together(self, **kwargs):
        return self._record(
            "frequently_bought_together", **kwargs
        )

    def retrieve_personalized_products(self, **kwargs):
        return self._record("personalized", **kwargs)

    def retrieve_cold_start_products(self, **kwargs):
        return self._record("cold_start", **kwargs)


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
    app.state.redis_client = None


@pytest.fixture
def tenant_and_api_key(db_session):
    tenant = Tenant(
        name="GET Cache Test Store",
        slug=f"get-cache-{uuid4().hex[:8]}",
    )

    db_session.add(tenant)
    db_session.flush()

    api_key, raw_key = create_api_key(
        tenant_id=tenant.id,
        name="GET Cache Integration Key",
    )

    db_session.add(api_key)
    db_session.commit()

    return tenant, raw_key


@pytest.fixture
def recommendation_service(client):
    service = FakeRecommendationService()

    app.dependency_overrides[
        get_recommendation_service
    ] = lambda: service

    return service


@pytest.fixture
def fake_redis(client):
    redis_client = FakeRedis()
    client.app.state.redis_client = redis_client
    return redis_client


def create_product(db_session, tenant_id):
    product = Product(
        tenant_id=tenant_id,
        external_id=str(uuid4()),
        title="GET Cache Test Product",
        description="Product for GET cache integration tests.",
        category="Electronics",
        subcategory="Accessories",
        price=100,
        currency="ETB",
        stock=5,
        is_active=True,
    )

    db_session.add(product)
    db_session.commit()
    db_session.refresh(product)

    return product


def create_customer(db_session, tenant_id):
    customer = Customer(
        tenant_id=tenant_id,
        external_id=str(uuid4()),
        email=f"{uuid4().hex}@example.com",
        display_name="GET Cache Test Customer",
        is_active=True,
    )

    db_session.add(customer)
    db_session.commit()
    db_session.refresh(customer)

    return customer


def request_get_endpoint(client, endpoint, raw_key):
    return client.get(
        endpoint,
        headers={"X-API-Key": raw_key},
    )


@pytest.fixture
def get_endpoint_cases(db_session, tenant_and_api_key):
    tenant, raw_key = tenant_and_api_key

    product = create_product(db_session, tenant.id)
    customer = create_customer(db_session, tenant.id)

    return [
        (
            "search",
            "/api/v1/recommendations/search?query=headphones&limit=5",
            "search",
        ),
        (
            "similar_products",
            (
                f"/api/v1/recommendations/products/"
                f"{product.id}/similar?limit=5"
            ),
            "similar_products",
        ),
        (
            "frequently_bought_together",
            (
                f"/api/v1/recommendations/products/"
                f"{product.id}/frequently-bought-together"
                "?limit=5&min_support=2"
            ),
            "frequently_bought_together",
        ),
        (
            "personalized",
            (
                f"/api/v1/recommendations/personalized/"
                f"{customer.id}?limit=5"
            ),
            "personalized",
        ),
        (
            "cold_start",
            "/api/v1/recommendations/cold-start?limit=5",
            "cold_start",
        ),
    ]


@pytest.mark.parametrize(
    ("namespace", "endpoint_index"),
    [
        ("search", 0),
        ("similar_products", 1),
        ("frequently_bought_together", 2),
        ("personalized", 3),
        ("cold_start", 4),
    ],
)
def test_get_route_cache_miss_and_hit(
    client,
    tenant_and_api_key,
    recommendation_service,
    fake_redis,
    get_endpoint_cases,
    namespace,
    endpoint_index,
):
    _, raw_key = tenant_and_api_key
    _, endpoint, expected_method = get_endpoint_cases[endpoint_index]

    first_response = request_get_endpoint(
        client, endpoint, raw_key
    )

    assert first_response.status_code == 200
    assert first_response.json()["total"] == 0

    assert len(recommendation_service.calls) == 1
    assert recommendation_service.calls[0]["method"] == expected_method

    assert len(fake_redis.get_calls) == 1
    assert len(fake_redis.set_calls) == 1

    cache_key = fake_redis.set_calls[0]["key"]
    assert f":{namespace}:" in cache_key

    # Every GET recommendation endpoint must use the configured TTL.
    assert fake_redis.set_calls[0]["ex"] == 300

    second_response = request_get_endpoint(
        client, endpoint, raw_key
    )

    assert second_response.status_code == 200
    assert second_response.json() == first_response.json()

    assert len(fake_redis.get_calls) == 2
    assert len(fake_redis.set_calls) == 1
    assert len(recommendation_service.calls) == 1


@pytest.mark.parametrize(
    ("namespace", "endpoint_index"),
    [
        ("search", 0),
        ("similar_products", 1),
        ("frequently_bought_together", 2),
        ("personalized", 3),
        ("cold_start", 4),
    ],
)
def test_get_routes_work_when_redis_is_disabled(
    client,
    tenant_and_api_key,
    recommendation_service,
    get_endpoint_cases,
    namespace,
    endpoint_index,
):
    _, raw_key = tenant_and_api_key
    _, endpoint, expected_method = get_endpoint_cases[endpoint_index]

    # Simulate Redis being disabled or unavailable.
    client.app.state.redis_client = None

    response = request_get_endpoint(
        client, endpoint, raw_key
    )

    assert response.status_code == 200
    assert response.json()["total"] == 0

    # Recommendations must still be generated normally.
    assert len(recommendation_service.calls) == 1
    assert recommendation_service.calls[0]["method"] == expected_method

    # Redis must remain disabled.
    assert client.app.state.redis_client is None


@pytest.mark.parametrize(
    "route",
    [
        "similar",
        "frequently_bought_together",
        "personalized",
    ],
)
def test_resource_ownership_is_validated_before_get_cache(
    client,
    db_session,
    tenant_and_api_key,
    fake_redis,
    recommendation_service,
    route,
):
    tenant_a, raw_key_a = tenant_and_api_key

    tenant_b = Tenant(
        name="Foreign GET Cache Store",
        slug=f"foreign-get-cache-{uuid4().hex[:8]}",
    )
    db_session.add(tenant_b)
    db_session.commit()
    db_session.refresh(tenant_b)

    if route == "personalized":
        foreign_customer = create_customer(
            db_session, tenant_b.id
        )
        endpoint = (
            f"/api/v1/recommendations/personalized/"
            f"{foreign_customer.id}"
        )
    else:
        foreign_product = create_product(
            db_session, tenant_b.id
        )

        if route == "similar":
            endpoint = (
                f"/api/v1/recommendations/products/"
                f"{foreign_product.id}/similar"
            )
        else:
            endpoint = (
                f"/api/v1/recommendations/products/"
                f"{foreign_product.id}/frequently-bought-together"
            )

    response = request_get_endpoint(
        client, endpoint, raw_key_a
    )

    assert response.status_code == 404

    # Authorization must reject the resource before Redis access.
    assert fake_redis.get_calls == []
    assert fake_redis.set_calls == []
    assert recommendation_service.calls == []


def test_personalized_cache_is_invalidated_by_generation_change(
    client,
    db_session,
    tenant_and_api_key,
    recommendation_service,
    fake_redis,
):
    tenant, raw_key = tenant_and_api_key
    customer = create_customer(db_session, tenant.id)

    endpoint = (
        f"/api/v1/recommendations/personalized/"
        f"{customer.id}?limit=5"
    )

    first_response = request_get_endpoint(
        client, endpoint, raw_key
    )

    assert first_response.status_code == 200
    assert len(recommendation_service.calls) == 1
    assert len(fake_redis.set_calls) == 1

    first_key = fake_redis.set_calls[0]["key"]

    bump_recommendation_cache_generation(
        db_session, tenant.id
    )
    db_session.commit()

    second_response = request_get_endpoint(
        client, endpoint, raw_key
    )

    assert second_response.status_code == 200
    assert len(recommendation_service.calls) == 2
    assert len(fake_redis.set_calls) == 2

    second_key = fake_redis.set_calls[1]["key"]

    assert first_key != second_key


def test_get_route_cache_bypasses_redis_read_failure(
    client,
    tenant_and_api_key,
    recommendation_service,
    fake_redis,
):
    _, raw_key = tenant_and_api_key
    fake_redis.fail_reads = True

    response = request_get_endpoint(
        client,
        "/api/v1/recommendations/cold-start?limit=5",
        raw_key,
    )

    assert response.status_code == 200
    assert response.json()["total"] == 0
    assert len(recommendation_service.calls) == 1


def test_get_route_cache_bypasses_redis_write_failure(
    client,
    tenant_and_api_key,
    recommendation_service,
    fake_redis,
):
    _, raw_key = tenant_and_api_key
    fake_redis.fail_writes = True

    response = request_get_endpoint(
        client,
        "/api/v1/recommendations/cold-start?limit=5",
        raw_key,
    )

    assert response.status_code == 200
    assert response.json()["total"] == 0
    assert len(recommendation_service.calls) == 1
    assert len(fake_redis.set_calls) == 1

@pytest.mark.parametrize(
    ("namespace", "endpoint_index"),
    [
        ("search", 0),
        ("similar_products", 1),
        ("frequently_bought_together", 2),
        ("personalized", 3),
        ("cold_start", 4),
    ],
)
def test_suspended_tenant_cannot_receive_cached_get_response(
    client,
    db_session,
    tenant_and_api_key,
    recommendation_service,
    fake_redis,
    get_endpoint_cases,
    namespace,
    endpoint_index,
):
    tenant, raw_key = tenant_and_api_key
    _, endpoint, expected_method = get_endpoint_cases[endpoint_index]

    first_response = request_get_endpoint(client, endpoint, raw_key)

    assert first_response.status_code == 200
    assert len(fake_redis.get_calls) == 1
    assert len(fake_redis.set_calls) == 1
    assert len(recommendation_service.calls) == 1
    assert recommendation_service.calls[0]["method"] == expected_method

    # Suspend the tenant after the response has entered the cache.
    tenant.is_active = False
    db_session.commit()

    second_response = request_get_endpoint(client, endpoint, raw_key)

    assert second_response.status_code == 401
    assert second_response.json()["detail"] == "Invalid or inactive API key."

    # The suspended tenant must not reach the cache.
    assert len(fake_redis.get_calls) == 1
    assert len(fake_redis.set_calls) == 1

    # The cached response must not bypass authentication.
    assert len(recommendation_service.calls) == 1
