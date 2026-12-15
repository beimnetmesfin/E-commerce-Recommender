
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from bamo.recommendation.candidate_generation.sources.trending import (
    TRENDING_WINDOW_DAYS,
    TrendingCandidateSource,
)
from bamo.recommendation.service import RecommendationService


class FakeEmbeddingService:
    dimension = 3


class FakeIndexManager:
    dimension = 3


@pytest.fixture
def fixed_time():
    return datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)


def test_retrieves_trending_products_with_seven_day_window(
    fixed_time,
):
    tenant_id = uuid4()
    expected_results = [("product-a", 15), ("product-b", 10)]
    repository_calls = []

    def fake_repository(**kwargs):
        repository_calls.append(kwargs)
        return expected_results

    source = TrendingCandidateSource(
        repository=fake_repository,
        clock=lambda: fixed_time,
    )

    db = object()

    results = source.retrieve_trending_products(
        db=db,
        tenant_id=tenant_id,
        limit=5,
    )

    assert results == expected_results
    assert len(repository_calls) == 1

    call = repository_calls[0]

    assert call["db"] is db
    assert call["tenant_id"] == tenant_id
    assert call["limit"] == 5
    assert call["since"] == fixed_time - timedelta(
        days=TRENDING_WINDOW_DAYS
    )


def test_normalizes_string_tenant_id(fixed_time):
    tenant_id = uuid4()
    received_tenants = []

    def fake_repository(**kwargs):
        received_tenants.append(kwargs["tenant_id"])
        return []

    source = TrendingCandidateSource(
        repository=fake_repository,
        clock=lambda: fixed_time,
    )

    results = source.retrieve_trending_products(
        db=object(),
        tenant_id=str(tenant_id),
    )

    assert results == []
    assert received_tenants == [tenant_id]


@pytest.mark.parametrize(
    "tenant_id",
    ["invalid-tenant", None],
)
def test_rejects_invalid_tenant_id(tenant_id, fixed_time):
    source = TrendingCandidateSource(
        repository=lambda **kwargs: [],
        clock=lambda: fixed_time,
    )

    with pytest.raises(ValueError, match="Invalid tenant ID"):
        source.retrieve_trending_products(
            db=object(),
            tenant_id=tenant_id,
        )


@pytest.mark.parametrize(
    "limit",
    [0, -1, 101, True, 1.5, "10"],
)
def test_rejects_invalid_limit(limit, fixed_time):
    source = TrendingCandidateSource(
        repository=lambda **kwargs: [],
        clock=lambda: fixed_time,
    )

    with pytest.raises(
        ValueError,
        match="Limit must be between 1 and 100",
    ):
        source.retrieve_trending_products(
            db=object(),
            tenant_id=uuid4(),
            limit=limit,
        )


def test_rejects_naive_clock_datetime():
    source = TrendingCandidateSource(
        repository=lambda **kwargs: [],
        clock=lambda: datetime(2026, 12, 5, 12, 0),
    )

    with pytest.raises(
        ValueError,
        match="Clock must return a timezone-aware datetime",
    ):
        source.retrieve_trending_products(
            db=object(),
            tenant_id=uuid4(),
        )


def test_recommendation_service_exposes_trending_retrieval(
    fixed_time,
):
    tenant_id = uuid4()
    expected_results = [("product-a", 20)]
    received_calls = []

    def fake_repository(**kwargs):
        received_calls.append(kwargs)
        return expected_results

    service = RecommendationService(
        embedding_service=FakeEmbeddingService(),
        index_manager=FakeIndexManager(),
        trending_repository=fake_repository,
        trending_clock=lambda: fixed_time,
    )

    db = object()

    results = service.retrieve_trending_products(
        db=db,
        tenant_id=tenant_id,
        limit=7,
    )

    assert results == expected_results
    assert len(received_calls) == 1
    assert received_calls[0]["db"] is db
    assert received_calls[0]["tenant_id"] == tenant_id
    assert received_calls[0]["limit"] == 7
