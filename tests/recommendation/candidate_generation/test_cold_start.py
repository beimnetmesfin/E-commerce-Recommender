
from types import SimpleNamespace
from uuid import uuid4

import pytest

from bamo.recommendation.candidate_generation.sources.cold_start import (
    ColdStartCandidateSource,
)
from bamo.recommendation.service import RecommendationService


class FakeTrendingSource:
    def __init__(self, results=None):
        self.results = results or []
        self.calls = []

    def retrieve_trending_products(self, **kwargs):
        self.calls.append(kwargs)
        return self.results


class FakeCatalogRepository:
    def __init__(self, products=None):
        self.products = products or []
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.products


class FakeEmbeddingService:
    dimension = 3


class FakeIndexManager:
    dimension = 3


@pytest.fixture
def products():
    return [
        SimpleNamespace(id=uuid4(), title="Product A"),
        SimpleNamespace(id=uuid4(), title="Product B"),
        SimpleNamespace(id=uuid4(), title="Product C"),
    ]


@pytest.fixture
def source():
    trending_source = FakeTrendingSource()
    catalog_repository = FakeCatalogRepository()

    cold_start_source = ColdStartCandidateSource(
        trending_source=trending_source,
        catalog_repository=catalog_repository,
    )

    return cold_start_source, trending_source, catalog_repository


def test_returns_trending_products_first_and_fills_from_catalog(
    source,
    products,
):
    cold_start_source, trending_source, catalog_repository = source

    trending_products = [
        (products[0], 20),
    ]
    catalog_products = [
        products[1],
        products[2],
    ]

    trending_source.results = trending_products
    catalog_repository.products = catalog_products

    db = object()
    tenant_id = uuid4()

    results = cold_start_source.retrieve_cold_start_products(
        db=db,
        tenant_id=tenant_id,
        limit=3,
    )

    assert results == [
        (products[0], 20),
        (products[1], None),
        (products[2], None),
    ]

    assert len(trending_source.calls) == 1
    assert trending_source.calls[0]["db"] is db
    assert trending_source.calls[0]["tenant_id"] == tenant_id
    assert trending_source.calls[0]["limit"] == 3

    assert len(catalog_repository.calls) == 1

    catalog_call = catalog_repository.calls[0]

    assert catalog_call["db"] is db
    assert catalog_call["tenant_id"] == tenant_id
    assert catalog_call["limit"] == 2
    assert catalog_call["exclude_product_ids"] == {
        products[0].id,
    }


def test_does_not_duplicate_trending_products(
    source,
    products,
):
    cold_start_source, trending_source, catalog_repository = source

    trending_source.results = [
        (products[0], 20),
        (products[0], 15),
    ]

    catalog_repository.products = [
        products[0],
        products[1],
    ]

    results = cold_start_source.retrieve_cold_start_products(
        db=object(),
        tenant_id=uuid4(),
        limit=3,
    )

    assert results == [
        (products[0], 20),
        (products[1], None),
    ]

    assert len({product.id for product, _ in results}) == len(results)


def test_does_not_call_catalog_when_trending_fills_limit(
    source,
    products,
):
    cold_start_source, trending_source, catalog_repository = source

    trending_source.results = [
        (products[0], 20),
        (products[1], 15),
    ]

    results = cold_start_source.retrieve_cold_start_products(
        db=object(),
        tenant_id=uuid4(),
        limit=2,
    )

    assert results == [
        (products[0], 20),
        (products[1], 15),
    ]

    assert catalog_repository.calls == []


def test_uses_catalog_when_no_trending_products_exist(
    source,
    products,
):
    cold_start_source, trending_source, catalog_repository = source

    catalog_repository.products = [
        products[0],
        products[1],
    ]

    results = cold_start_source.retrieve_cold_start_products(
        db=object(),
        tenant_id=uuid4(),
        limit=2,
    )

    assert results == [
        (products[0], None),
        (products[1], None),
    ]

    assert len(trending_source.calls) == 1
    assert len(catalog_repository.calls) == 1

    assert catalog_repository.calls[0]["limit"] == 2
    assert catalog_repository.calls[0]["exclude_product_ids"] == set()


def test_returns_empty_when_no_products_are_available(source):
    cold_start_source, _, catalog_repository = source

    results = cold_start_source.retrieve_cold_start_products(
        db=object(),
        tenant_id=uuid4(),
        limit=10,
    )

    assert results == []
    assert catalog_repository.calls[0]["limit"] == 10


def test_does_not_exceed_requested_limit(source, products):
    cold_start_source, trending_source, catalog_repository = source

    trending_source.results = [
        (products[0], 20),
    ]

    catalog_repository.products = products

    results = cold_start_source.retrieve_cold_start_products(
        db=object(),
        tenant_id=uuid4(),
        limit=2,
    )

    assert len(results) == 2
    assert results[0] == (products[0], 20)
    assert results[1] == (products[1], None)
    assert catalog_repository.calls[0]["limit"] == 1


def test_normalizes_string_tenant_id(source):
    cold_start_source, trending_source, catalog_repository = source

    tenant_id = uuid4()

    cold_start_source.retrieve_cold_start_products(
        db=object(),
        tenant_id=str(tenant_id),
        limit=5,
    )

    assert trending_source.calls[0]["tenant_id"] == tenant_id
    assert catalog_repository.calls[0]["tenant_id"] == tenant_id


@pytest.mark.parametrize(
    "tenant_id",
    ["invalid-tenant", None, 123],
)
def test_rejects_invalid_tenant_id(source, tenant_id):
    cold_start_source, trending_source, catalog_repository = source

    with pytest.raises(ValueError, match="Invalid tenant ID"):
        cold_start_source.retrieve_cold_start_products(
            db=object(),
            tenant_id=tenant_id,
        )

    assert trending_source.calls == []
    assert catalog_repository.calls == []


@pytest.mark.parametrize(
    "limit",
    [0, -1, 101, True, 1.5, "10"],
)
def test_rejects_invalid_limit(source, limit):
    cold_start_source, trending_source, catalog_repository = source

    with pytest.raises(
        ValueError,
        match="Limit must be between 1 and 100",
    ):
        cold_start_source.retrieve_cold_start_products(
            db=object(),
            tenant_id=uuid4(),
            limit=limit,
        )

    assert trending_source.calls == []
    assert catalog_repository.calls == []


def test_recommendation_service_exposes_cold_start_retrieval(
    products,
):
    tenant_id = uuid4()
    db = object()

    trending_results = [
        (products[0], 25),
    ]

    catalog_products = [
        products[1],
    ]

    trending_calls = []
    catalog_calls = []

    def fake_trending_repository(**kwargs):
        trending_calls.append(kwargs)
        return trending_results

    def fake_catalog_repository(**kwargs):
        catalog_calls.append(kwargs)
        return catalog_products

    service = RecommendationService(
        embedding_service=FakeEmbeddingService(),
        index_manager=FakeIndexManager(),
        trending_repository=fake_trending_repository,
        cold_start_catalog_repository=fake_catalog_repository,
    )

    results = service.retrieve_cold_start_products(
        db=db,
        tenant_id=tenant_id,
        limit=2,
    )

    assert results == [
        (products[0], 25),
        (products[1], None),
    ]

    assert len(trending_calls) == 1
    assert trending_calls[0]["db"] is db
    assert trending_calls[0]["tenant_id"] == tenant_id
    assert trending_calls[0]["limit"] == 2

    assert len(catalog_calls) == 1
    assert catalog_calls[0]["db"] is db
    assert catalog_calls[0]["tenant_id"] == tenant_id
    assert catalog_calls[0]["limit"] == 1
    assert catalog_calls[0]["exclude_product_ids"] == {
        products[0].id,
    }
