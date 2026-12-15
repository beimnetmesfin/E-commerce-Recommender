
from types import SimpleNamespace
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
from bamo.database.models.product import Product
from bamo.database.models.tenant import Tenant
from bamo.database.session import get_db
from bamo.dependencies import get_current_tenant
from bamo.main import app
from bamo.recommendation.candidate_generation.candidate import (
    CandidateStrategy,
)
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
            {
                "key": key,
                "value": value,
                "ex": ex,
            }
        )

        if self.fail_writes:
            raise RedisError("Simulated Redis write failure.")

        self.data[key] = value
        self.expirations[key] = ex
        return True


class FakeRecommendationService:
    def __init__(self):
        self.calls = []
        self.orchestration_calls = []

    def retrieve_trending_products_with_metadata(self, **kwargs):
        self.calls.append(
            {
                "strategy": CandidateStrategy.TRENDING,
                **kwargs,
            }
        )
        return []

    def orchestrate_candidates(self, candidates, context):
        self.orchestration_calls.append(
            {
                "candidates": candidates,
                "context": context,
            }
        )

        return SimpleNamespace(
            recommendations=(),
            total_excluded=0,
        )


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
        name="Cache Test Store",
        slug=f"cache-test-{uuid4().hex[:8]}",
    )

    db_session.add(tenant)
    db_session.flush()

    api_key, raw_key = create_api_key(
        tenant_id=tenant.id,
        name="Cache Integration Test Key",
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
        title="Cache Test Product",
        description="Product used in cache authorization tests.",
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


def post_trending_recommendations(client, raw_key):
    return client.post(
        "/api/v1/recommendations/orchestrate",
        json={
            "strategies": ["trending"],
            "limit": 5,
            "candidate_limit": 20,
        },
        headers={"X-API-Key": raw_key},
    )


def test_cache_miss_generates_and_stores_response(
    client,
    tenant_and_api_key,
    recommendation_service,
    fake_redis,
):
    _, raw_key = tenant_and_api_key

    response = post_trending_recommendations(client, raw_key)

    assert response.status_code == 200
    assert response.json() == {
        "items": [],
        "total": 0,
        "total_excluded": 0,
    }

    assert len(fake_redis.get_calls) == 1
    assert len(fake_redis.set_calls) == 1
    assert fake_redis.set_calls[0]["ex"] == 300

    assert len(recommendation_service.calls) == 1
    assert len(recommendation_service.orchestration_calls) == 1


def test_cache_hit_skips_candidate_generation(
    client,
    tenant_and_api_key,
    recommendation_service,
    fake_redis,
):
    _, raw_key = tenant_and_api_key

    first_response = post_trending_recommendations(client, raw_key)
    second_response = post_trending_recommendations(client, raw_key)

    assert first_response.status_code == 200
    assert second_response.status_code == 200
    assert second_response.json() == first_response.json()

    assert len(fake_redis.get_calls) == 2
    assert len(fake_redis.set_calls) == 1

    # The second request is served from Redis.
    assert len(recommendation_service.calls) == 1
    assert len(recommendation_service.orchestration_calls) == 1


def test_generation_change_invalidates_previous_cache_entry(
    client,
    db_session,
    tenant_and_api_key,
    recommendation_service,
    fake_redis,
):
    tenant, raw_key = tenant_and_api_key

    first_response = post_trending_recommendations(client, raw_key)
    assert first_response.status_code == 200

    first_key = fake_redis.set_calls[0]["key"]

    new_generation = bump_recommendation_cache_generation(
        db=db_session,
        tenant_id=tenant.id,
    )
    db_session.commit()

    assert new_generation == 1

    second_response = post_trending_recommendations(client, raw_key)

    assert second_response.status_code == 200
    assert len(recommendation_service.calls) == 2
    assert len(fake_redis.set_calls) == 2

    second_key = fake_redis.set_calls[1]["key"]

    assert first_key != second_key
    assert ":0:" in first_key
    assert ":1:" in second_key


def test_cache_keys_are_isolated_between_tenants(
    client,
    db_session,
    recommendation_service,
    fake_redis,
):
    tenant_a = Tenant(
        name="Tenant A",
        slug=f"tenant-a-{uuid4().hex[:8]}",
    )
    tenant_b = Tenant(
        name="Tenant B",
        slug=f"tenant-b-{uuid4().hex[:8]}",
    )

    db_session.add_all([tenant_a, tenant_b])
    db_session.flush()

    api_key_a, raw_key_a = create_api_key(
        tenant_id=tenant_a.id,
        name="Tenant A Key",
    )
    api_key_b, raw_key_b = create_api_key(
        tenant_id=tenant_b.id,
        name="Tenant B Key",
    )

    db_session.add_all([api_key_a, api_key_b])
    db_session.commit()

    response_a = post_trending_recommendations(client, raw_key_a)
    response_b = post_trending_recommendations(client, raw_key_b)

    assert response_a.status_code == 200
    assert response_b.status_code == 200

    assert len(fake_redis.set_calls) == 2
    assert len(recommendation_service.calls) == 2

    key_a = fake_redis.set_calls[0]["key"]
    key_b = fake_redis.set_calls[1]["key"]

    assert key_a != key_b
    assert str(tenant_a.id) in key_a
    assert str(tenant_b.id) in key_b


def test_reference_ownership_is_validated_before_cache_access(
    client,
    db_session,
    recommendation_service,
    fake_redis,
):
    tenant_a = Tenant(
        name="Tenant A",
        slug=f"tenant-a-{uuid4().hex[:8]}",
    )
    tenant_b = Tenant(
        name="Tenant B",
        slug=f"tenant-b-{uuid4().hex[:8]}",
    )

    db_session.add_all([tenant_a, tenant_b])
    db_session.flush()

    api_key_a, raw_key_a = create_api_key(
        tenant_id=tenant_a.id,
        name="Tenant A Key",
    )

    db_session.add(api_key_a)
    db_session.commit()

    product_b = create_product(db_session, tenant_b.id)

    response = client.post(
        "/api/v1/recommendations/orchestrate",
        json={
            "strategies": ["similar_products"],
            "product_id": str(product_b.id),
        },
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Product not found."

    # Redis must not be consulted for an unauthorized reference.
    assert fake_redis.get_calls == []
    assert fake_redis.set_calls == []

    assert recommendation_service.calls == []
    assert recommendation_service.orchestration_calls == []


def test_redis_read_and_write_failures_do_not_break_recommendations(
    client,
    tenant_and_api_key,
    recommendation_service,
    fake_redis,
):
    _, raw_key = tenant_and_api_key

    fake_redis.fail_reads = True
    fake_redis.fail_writes = True

    response = post_trending_recommendations(client, raw_key)

    assert response.status_code == 200
    assert response.json()["total"] == 0

    assert len(fake_redis.get_calls) == 1
    assert len(fake_redis.set_calls) == 1

    assert len(recommendation_service.calls) == 1
    assert len(recommendation_service.orchestration_calls) == 1


def test_recommendations_work_when_redis_is_disabled(
    client,
    tenant_and_api_key,
    recommendation_service,
):
    _, raw_key = tenant_and_api_key

    client.app.state.redis_client = None

    response = post_trending_recommendations(client, raw_key)

    assert response.status_code == 200
    assert response.json()["total"] == 0

    assert len(recommendation_service.calls) == 1
    assert len(recommendation_service.orchestration_calls) == 1

def test_suspended_tenant_cannot_receive_cached_orchestration_response(
    client,
    db_session,
    tenant_and_api_key,
    recommendation_service,
    fake_redis,
):
    tenant, raw_key = tenant_and_api_key

    first_response = post_trending_recommendations(client, raw_key)

    assert first_response.status_code == 200
    assert len(fake_redis.get_calls) == 1
    assert len(fake_redis.set_calls) == 1

    # Suspend the tenant after a valid response has been cached.
    tenant.is_active = False
    db_session.commit()

    second_response = post_trending_recommendations(client, raw_key)

    assert second_response.status_code == 401
    assert second_response.json()["detail"] == "Invalid or inactive API key."

    # Authentication must reject the request before Redis is accessed.
    assert len(fake_redis.get_calls) == 1
    assert len(fake_redis.set_calls) == 1

    # No recommendation generation should occur after suspension.
    assert len(recommendation_service.calls) == 1
    assert len(recommendation_service.orchestration_calls) == 1
