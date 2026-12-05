
from uuid import uuid4

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.database.base import Base
from bamo.database.models import Product, Tenant
from bamo.recommendation.service import (
    RecommendationIndexNotReadyError,
    RecommendationService,
)


class FakeEmbeddingService:
    def __init__(self, dimension=3):
        self.dimension = dimension
        self.encoded_texts = []
        self.encoded_batch_sizes = []

    def encode(self, texts, batch_size=32):
        self.encoded_texts.append(texts)
        self.encoded_batch_sizes.append(batch_size)

        return np.array(
            [[1.0, 0.0, 0.0]],
            dtype=np.float32,
        )


class FakeIndexManager:
    def __init__(
        self,
        dimension=3,
        results=None,
        product_count=None,
    ):
        self.dimension = dimension
        self.results = results or []
        self.product_count = product_count

        self.refreshed_tenants = []
        self.searched_tenants = []
        self.search_queries = []
        self.search_limits = []
        self.refresh_error = None

    def refresh_tenant(self, tenant_id):
        self.refreshed_tenants.append(tenant_id)

        if self.refresh_error:
            raise self.refresh_error

    def get_product_count(self, tenant_id):
        return (
            self.product_count
            if self.product_count is not None
            else len(self.results)
        )

    def search(self, tenant_id, query_embeddings, k):
        self.searched_tenants.append(tenant_id)
        self.search_queries.append(query_embeddings)
        self.search_limits.append(k)

        return [self.results[:k]]


@pytest.fixture
def engine():
    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(test_engine)

    yield test_engine

    Base.metadata.drop_all(test_engine)
    test_engine.dispose()


@pytest.fixture
def session_factory(engine):
    return sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )


@pytest.fixture
def db_session(session_factory):
    with session_factory() as session:
        yield session


@pytest.fixture
def tenants(db_session):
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

    return tenant_a, tenant_b


@pytest.fixture
def dependencies(session_factory):
    embedding_service = FakeEmbeddingService()
    index_manager = FakeIndexManager()

    service = RecommendationService(
        embedding_service=embedding_service,
        index_manager=index_manager,
        session_factory=session_factory,
    )

    return service, embedding_service, index_manager


def create_product(
    db_session,
    tenant_id,
    *,
    active=True,
    title="Test product",
):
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
        is_active=active,
    )

    db_session.add(product)
    db_session.flush()

    return product


def test_retrieves_candidates_for_requested_tenant(
    db_session,
    tenants,
    dependencies,
):
    tenant_a, tenant_b = tenants

    product_a = create_product(db_session, tenant_a.id)
    product_b = create_product(db_session, tenant_b.id)

    service, _, index_manager = dependencies

    index_manager.results = [
        (product_a.id, 0.95),
        (product_b.id, 0.90),
    ]

    results = service.retrieve_candidates(
        db=db_session,
        tenant_id=tenant_a.id,
        query="wireless headphones",
        limit=10,
    )

    assert [product.id for product, _ in results] == [
        product_a.id
    ]

    assert index_manager.searched_tenants == [tenant_a.id]
    assert index_manager.refreshed_tenants == [tenant_a.id]


def test_excludes_inactive_products(
    db_session,
    tenants,
    dependencies,
):
    tenant_a, _ = tenants

    active_product = create_product(
        db_session,
        tenant_a.id,
        active=True,
    )

    inactive_product = create_product(
        db_session,
        tenant_a.id,
        active=False,
    )

    service, _, index_manager = dependencies

    index_manager.results = [
        (inactive_product.id, 0.99),
        (active_product.id, 0.90),
    ]

    results = service.retrieve_candidates(
        db_session,
        tenant_a.id,
        "electronics",
    )

    assert [product.id for product, _ in results] == [
        active_product.id
    ]


def test_preserves_faiss_ranking_order(
    db_session,
    tenants,
    dependencies,
):
    tenant_a, _ = tenants

    product_a = create_product(
        db_session,
        tenant_a.id,
        title="Product A",
    )

    product_b = create_product(
        db_session,
        tenant_a.id,
        title="Product B",
    )

    product_c = create_product(
        db_session,
        tenant_a.id,
        title="Product C",
    )

    service, _, index_manager = dependencies

    index_manager.results = [
        (product_c.id, 0.98),
        (product_a.id, 0.95),
        (product_b.id, 0.87),
    ]

    results = service.retrieve_candidates(
        db_session,
        tenant_a.id,
        "electronics",
    )

    assert [product.id for product, _ in results] == [
        product_c.id,
        product_a.id,
        product_b.id,
    ]

    assert [score for _, score in results] == [
        0.98,
        0.95,
        0.87,
    ]


def test_passes_query_to_embedding_service(
    db_session,
    tenants,
    dependencies,
):
    tenant_a, _ = tenants

    service, embedding_service, index_manager = dependencies
    index_manager.product_count = 10

    service.retrieve_candidates(
        db_session,
        tenant_a.id,
        "  wireless headphones  ",
        limit=5,
    )

    assert embedding_service.encoded_texts == [
        ["wireless headphones"]
    ]

    assert embedding_service.encoded_batch_sizes == [1]
    assert index_manager.search_limits == [5]

    assert index_manager.search_queries[0].shape == (1, 3)


def test_returns_empty_list_when_index_has_no_candidates(
    db_session,
    tenants,
    dependencies,
):
    tenant_a, _ = tenants

    service, _, index_manager = dependencies
    index_manager.results = []

    results = service.retrieve_candidates(
        db_session,
        tenant_a.id,
        "electronics",
    )

    assert results == []
    assert index_manager.search_limits == []


def test_expands_search_when_candidates_are_inactive_or_missing(
    db_session,
    tenants,
    dependencies,
):
    tenant_a, _ = tenants

    inactive_product = create_product(
        db_session,
        tenant_a.id,
        active=False,
        title="Inactive product",
    )

    product_a = create_product(
        db_session,
        tenant_a.id,
        title="Product A",
    )

    product_b = create_product(
        db_session,
        tenant_a.id,
        title="Product B",
    )

    missing_product_id = uuid4()

    service, _, index_manager = dependencies

    index_manager.product_count = 5
    index_manager.results = [
        (missing_product_id, 0.99),
        (inactive_product.id, 0.98),
        (product_a.id, 0.95),
        (product_b.id, 0.90),
        (uuid4(), 0.85),
    ]

    results = service.retrieve_candidates(
        db_session,
        tenant_a.id,
        "electronics",
        limit=2,
    )

    assert [product.id for product, _ in results] == [
        product_a.id,
        product_b.id,
    ]

    assert [score for _, score in results] == [
        0.95,
        0.90,
    ]

    assert index_manager.search_limits == [2, 4]


def test_returns_available_products_after_exhausting_index(
    db_session,
    tenants,
    dependencies,
):
    tenant_a, _ = tenants

    inactive_product = create_product(
        db_session,
        tenant_a.id,
        active=False,
    )

    active_product = create_product(
        db_session,
        tenant_a.id,
        title="Only active product",
    )

    service, _, index_manager = dependencies

    index_manager.product_count = 4
    index_manager.results = [
        (uuid4(), 0.99),
        (inactive_product.id, 0.95),
        (active_product.id, 0.90),
        (uuid4(), 0.85),
    ]

    results = service.retrieve_candidates(
        db_session,
        tenant_a.id,
        "electronics",
        limit=3,
    )

    assert [product.id for product, _ in results] == [
        active_product.id
    ]

    assert index_manager.search_limits == [3, 4]


def test_rejects_invalid_tenant_id(
    db_session,
    dependencies,
):
    service, _, _ = dependencies

    with pytest.raises(ValueError, match="Invalid tenant ID"):
        service.retrieve_candidates(
            db_session,
            "not-a-uuid",
            "electronics",
        )


@pytest.mark.parametrize(
    "query",
    [
        "",
        " ",
        None,
        123,
    ],
)
def test_rejects_invalid_query(
    db_session,
    tenants,
    dependencies,
    query,
):
    tenant_a, _ = tenants
    service, _, _ = dependencies

    with pytest.raises(ValueError, match="Query must not be empty"):
        service.retrieve_candidates(
            db_session,
            tenant_a.id,
            query,
        )


@pytest.mark.parametrize(
    "limit",
    [
        0,
        -1,
        101,
        True,
        1.5,
        "10",
    ],
)
def test_rejects_invalid_limit(
    db_session,
    tenants,
    dependencies,
    limit,
):
    tenant_a, _ = tenants
    service, _, _ = dependencies

    with pytest.raises(ValueError, match="Limit must be between 1 and 100"):
        service.retrieve_candidates(
            db_session,
            tenant_a.id,
            "electronics",
            limit=limit,
        )


def test_rejects_embedding_dimension_mismatch():
    with pytest.raises(
        ValueError,
        match="Embedding service dimension does not match",
    ):
        RecommendationService(
            embedding_service=FakeEmbeddingService(dimension=3),
            index_manager=FakeIndexManager(dimension=4),
        )


def test_raises_when_tenant_index_is_not_published(
    db_session,
    tenants,
    dependencies,
):
    tenant_a, _ = tenants

    service, _, index_manager = dependencies

    index_manager.refresh_error = FileNotFoundError(
        "Published index not found"
    )

    with pytest.raises(RecommendationIndexNotReadyError):
        service.retrieve_candidates(
            db_session,
            tenant_a.id,
            "electronics",
        )
