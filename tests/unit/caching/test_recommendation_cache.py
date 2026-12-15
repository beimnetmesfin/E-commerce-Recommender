
from uuid import uuid4

import pytest
from pydantic import BaseModel
from redis.exceptions import RedisError

from bamo.caching.recommendation_cache import RecommendationCache


class FakeRequest(BaseModel):
    strategies: list[str]
    query: str | None = None
    limit: int = 10


class FakeResponse(BaseModel):
    items: list[str]
    total: int


class FakeRedis:
    def __init__(self):
        self.data = {}
        self.expirations = {}
        self.raise_on_get = False
        self.raise_on_set = False

    def get(self, key):
        if self.raise_on_get:
            raise RedisError("Redis read failed.")
        return self.data.get(key)

    def set(self, key, value, ex=None):
        if self.raise_on_set:
            raise RedisError("Redis write failed.")
        self.data[key] = value
        self.expirations[key] = ex
        return True


@pytest.fixture
def tenant_id():
    return uuid4()


@pytest.fixture
def request_model():
    return FakeRequest(
        strategies=["trending", "cold_start"],
        limit=5,
    )


@pytest.fixture
def response_model():
    return FakeResponse(
        items=["product-1", "product-2"],
        total=2,
    )


@pytest.fixture
def fake_redis():
    return FakeRedis()


@pytest.fixture
def cache(fake_redis):
    return RecommendationCache(
        redis_client=fake_redis,
        ttl_seconds=300,
    )


def test_cache_key_contains_tenant_generation_and_namespace(
    tenant_id,
    request_model,
):
    key = RecommendationCache.build_key(
        tenant_id=tenant_id,
        generation=7,
        namespace="orchestrate",
        request=request_model,
    )

    assert key.startswith(
        f"bamo:recommendations:v2:{tenant_id}:7:orchestrate:"
    )


def test_cache_key_is_deterministic(tenant_id):
    first_request = FakeRequest(
        strategies=["trending", "cold_start"],
        limit=5,
    )
    second_request = FakeRequest(
        limit=5,
        strategies=["trending", "cold_start"],
    )

    first_key = RecommendationCache.build_key(
        tenant_id, 0, "orchestrate", first_request
    )
    second_key = RecommendationCache.build_key(
        tenant_id, 0, "orchestrate", second_request
    )

    assert first_key == second_key


def test_different_namespaces_produce_different_keys(
    tenant_id,
    request_model,
):
    search_key = RecommendationCache.build_key(
        tenant_id, 0, "search", request_model
    )
    similar_key = RecommendationCache.build_key(
        tenant_id, 0, "similar_products", request_model
    )

    assert search_key != similar_key


def test_same_request_in_same_namespace_produces_same_key(
    tenant_id,
    request_model,
):
    first_key = RecommendationCache.build_key(
        tenant_id, 0, "search", request_model
    )
    second_key = RecommendationCache.build_key(
        tenant_id, 0, "search", request_model
    )

    assert first_key == second_key


def test_different_tenants_produce_different_keys(request_model):
    first_key = RecommendationCache.build_key(
        uuid4(), 0, "search", request_model
    )
    second_key = RecommendationCache.build_key(
        uuid4(), 0, "search", request_model
    )

    assert first_key != second_key


def test_different_generations_produce_different_keys(
    tenant_id,
    request_model,
):
    first_key = RecommendationCache.build_key(
        tenant_id, 0, "search", request_model
    )
    second_key = RecommendationCache.build_key(
        tenant_id, 1, "search", request_model
    )

    assert first_key != second_key


def test_different_requests_produce_different_keys(tenant_id):
    first_request = FakeRequest(
        strategies=["trending"],
        limit=5,
    )
    second_request = FakeRequest(
        strategies=["trending"],
        limit=10,
    )

    first_key = RecommendationCache.build_key(
        tenant_id, 0, "orchestrate", first_request
    )
    second_key = RecommendationCache.build_key(
        tenant_id, 0, "orchestrate", second_request
    )

    assert first_key != second_key


def test_build_key_rejects_invalid_tenant_id(request_model):
    with pytest.raises(TypeError):
        RecommendationCache.build_key(
            "not-a-uuid", 0, "search", request_model
        )


@pytest.mark.parametrize("generation", [-1, True, 1.5])
def test_build_key_rejects_invalid_generation(
    tenant_id,
    request_model,
    generation,
):
    with pytest.raises(ValueError):
        RecommendationCache.build_key(
            tenant_id, generation, "search", request_model
        )


@pytest.mark.parametrize(
    "namespace",
    [
        "",
        "Search",
        "search endpoint",
        "search/other",
        "1search",
        "a" * 65,
        None,
    ],
)
def test_build_key_rejects_invalid_namespace(
    tenant_id,
    request_model,
    namespace,
):
    with pytest.raises(ValueError):
        RecommendationCache.build_key(
            tenant_id, 0, namespace, request_model
        )


def test_set_and_get_round_trip(
    cache,
    tenant_id,
    request_model,
    response_model,
):
    stored = cache.set(
        tenant_id,
        0,
        "orchestrate",
        request_model,
        response_model,
    )

    retrieved = cache.get(
        tenant_id,
        0,
        "orchestrate",
        request_model,
        FakeResponse,
    )

    assert stored is True
    assert retrieved == response_model
    assert isinstance(retrieved, FakeResponse)


def test_different_namespaces_do_not_share_cached_responses(
    cache,
    tenant_id,
    request_model,
    response_model,
):
    cache.set(
        tenant_id,
        0,
        "search",
        request_model,
        response_model,
    )

    result = cache.get(
        tenant_id,
        0,
        "similar_products",
        request_model,
        FakeResponse,
    )

    assert result is None


def test_set_uses_configured_ttl(
    cache,
    fake_redis,
    tenant_id,
    request_model,
    response_model,
):
    cache.set(
        tenant_id,
        0,
        "search",
        request_model,
        response_model,
    )

    key = RecommendationCache.build_key(
        tenant_id, 0, "search", request_model
    )

    assert fake_redis.expirations[key] == 300


def test_cache_miss_returns_none(cache, tenant_id, request_model):
    result = cache.get(
        tenant_id,
        0,
        "search",
        request_model,
        FakeResponse,
    )

    assert result is None


def test_disabled_cache_does_not_access_redis(
    tenant_id,
    request_model,
    response_model,
):
    cache = RecommendationCache(redis_client=None)

    assert cache.enabled is False
    assert cache.get(
        tenant_id,
        0,
        "search",
        request_model,
        FakeResponse,
    ) is None

    assert cache.set(
        tenant_id,
        0,
        "search",
        request_model,
        response_model,
    ) is False


def test_redis_read_error_returns_cache_miss(
    cache,
    fake_redis,
    tenant_id,
    request_model,
):
    fake_redis.raise_on_get = True

    result = cache.get(
        tenant_id,
        0,
        "search",
        request_model,
        FakeResponse,
    )

    assert result is None


def test_redis_write_error_returns_false(
    cache,
    fake_redis,
    tenant_id,
    request_model,
    response_model,
):
    fake_redis.raise_on_set = True

    result = cache.set(
        tenant_id,
        0,
        "search",
        request_model,
        response_model,
    )

    assert result is False


def test_invalid_json_returns_cache_miss(
    cache,
    fake_redis,
    tenant_id,
    request_model,
):
    key = RecommendationCache.build_key(
        tenant_id, 0, "search", request_model
    )
    fake_redis.data[key] = "{invalid-json"

    result = cache.get(
        tenant_id,
        0,
        "search",
        request_model,
        FakeResponse,
    )

    assert result is None


def test_invalid_response_schema_returns_cache_miss(
    cache,
    fake_redis,
    tenant_id,
    request_model,
):
    key = RecommendationCache.build_key(
        tenant_id, 0, "search", request_model
    )
    fake_redis.data[key] = '{"unexpected": "payload"}'

    result = cache.get(
        tenant_id,
        0,
        "search",
        request_model,
        FakeResponse,
    )

    assert result is None


def test_bytes_payload_is_supported(
    cache,
    fake_redis,
    tenant_id,
    request_model,
    response_model,
):
    key = RecommendationCache.build_key(
        tenant_id, 0, "search", request_model
    )
    fake_redis.data[key] = (
        response_model.model_dump_json().encode("utf-8")
    )

    result = cache.get(
        tenant_id,
        0,
        "search",
        request_model,
        FakeResponse,
    )

    assert result == response_model


@pytest.mark.parametrize("ttl", [0, -1, True, 1.5])
def test_invalid_ttl_is_rejected(ttl):
    with pytest.raises(ValueError):
        RecommendationCache(
            redis_client=FakeRedis(),
            ttl_seconds=ttl,
        )


def test_request_must_be_pydantic_model(tenant_id):
    with pytest.raises(TypeError):
        RecommendationCache.build_key(
            tenant_id,
            0,
            "search",
            {"strategies": ["trending"]},
        )


def test_response_must_be_pydantic_model(
    tenant_id,
    request_model,
):
    cache = RecommendationCache(FakeRedis())

    with pytest.raises(TypeError):
        cache.set(
            tenant_id,
            0,
            "search",
            request_model,
            {"items": []},
        )
