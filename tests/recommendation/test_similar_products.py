
from uuid import uuid4

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.database.base import Base
from bamo.database.models import Product, Tenant
from bamo.recommendation.service import (
    RecommendationProductNotFoundError,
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
        self.search_limits = []
        self.search_queries = []
        self.refresh_error = None

    def refresh_tenant(self, tenant_id):
        self.refreshed_tenants.append(tenant_id)

        if self.refresh_error:
            raise self.refresh_error

    def get_product_count(self, tenant_id):
        if self.product_count is not None:
            return self.product_count

        return len(self.results)

    def search(self, tenant_id, query_embeddings, k):
        self.searched_tenants.append(tenant_id)
        self.search_limits.append(k)
        self.search_queries.append(query_embeddings)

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
    category="Electronics",
):
    product = Product(
        tenant_id=tenant_id,
        external_id=str(uuid4()),
        title=title,
        description="Test product description",
        category=category,
        subcategory="Accessories",
        price=100,
        currency="ETB",
        stock=10,
        is_active=active,
    )

    db_session.add(product)
    db_session.flush()

    return product


def test_retrieves_similar_products_and_excludes_source_product(
    db_session,
    tenants,
    dependencies,
):
    tenant_a, _ = tenants

    source_product = create_product(
        db_session,
        tenant_a.id,
        title="Wireless headphones",
    )

    similar_product = create_product(
        db_session,
        tenant_a.id,
        title="Bluetooth headphones",
    )

    another_product = create_product(
        db_session,
        tenant_a.id,
        title="Wireless earbuds",
    )

    service, _, index_manager = dependencies

    index_manager.results = [
        (source_product.id, 1.00),
        (similar_product.id, 0.95),
        (another_product.id, 0.90),
    ]

    results = service.retrieve_similar_products(
        db=db_session,
        tenant_id=tenant_a.id,
        product_id=source_product.id,
        limit=2,
    )

    assert [product.id for product, _ in results] == [
        similar_product.id,
        another_product.id,
    ]

    assert source_product.id not in [
        product.id for product, _ in results
    ]


def test_uses_product_text_to_generate_embedding(
    db_session,
    tenants,
    dependencies,
):
    tenant_a, _ = tenants

    source_product = create_product(
        db_session,
        tenant_a.id,
        title="Wireless headphones",
        category="Electronics",
    )

    service, embedding_service, index_manager = dependencies

    index_manager.results = [
        (source_product.id, 1.00),
    ]

    service.retrieve_similar_products(
        db_session,
        tenant_a.id,
        source_product.id,
    )

    assert embedding_service.encoded_texts == [
        [
            "Title: Wireless headphones. "
            "Description: Test product description. "
            "Category: Electronics. "
            "Subcategory: Accessories"
        ]
    ]

    assert embedding_service.encoded_batch_sizes == [1]
    assert index_manager.searched_tenants == [tenant_a.id]
    assert index_manager.search_queries[0].shape == (1, 3)


def test_excludes_products_from_other_tenants(
    db_session,
    tenants,
    dependencies,
):
    tenant_a, tenant_b = tenants

    source_product = create_product(
        db_session,
        tenant_a.id,
        title="Wireless headphones",
    )

    tenant_a_product = create_product(
        db_session,
        tenant_a.id,
        title="Bluetooth headphones",
    )

    tenant_b_product = create_product(
        db_session,
        tenant_b.id,
        title="Other tenant headphones",
    )

    service, _, index_manager = dependencies

    index_manager.results = [
        (source_product.id, 1.00),
        (tenant_b_product.id, 0.99),
        (tenant_a_product.id, 0.95),
    ]

    results = service.retrieve_similar_products(
        db_session,
        tenant_a.id,
        source_product.id,
    )

    assert [product.id for product, _ in results] == [
        tenant_a_product.id
    ]


def test_excludes_inactive_similar_products(
    db_session,
    tenants,
    dependencies,
):
    tenant_a, _ = tenants

    source_product = create_product(
        db_session,
        tenant_a.id,
        title="Wireless headphones",
    )

    inactive_product = create_product(
        db_session,
        tenant_a.id,
        title="Inactive headphones",
        active=False,
    )

    active_product = create_product(
        db_session,
        tenant_a.id,
        title="Active headphones",
    )

    service, _, index_manager = dependencies

    index_manager.results = [
        (source_product.id, 1.00),
        (inactive_product.id, 0.99),
        (active_product.id, 0.95),
    ]

    results = service.retrieve_similar_products(
        db_session,
        tenant_a.id,
        source_product.id,
    )

    assert [product.id for product, _ in results] == [
        active_product.id
    ]


@pytest.mark.parametrize(
    "source_is_active",
    [True, False],
)
def test_rejects_missing_or_inactive_source_product(
    db_session,
    tenants,
    dependencies,
    source_is_active,
):
    tenant_a, _ = tenants

    if source_is_active:
        product_id = uuid4()
    else:
        product = create_product(
            db_session,
            tenant_a.id,
            active=False,
        )
        product_id = product.id

    service, _, index_manager = dependencies

    with pytest.raises(RecommendationProductNotFoundError):
        service.retrieve_similar_products(
            db_session,
            tenant_a.id,
            product_id,
        )

    assert index_manager.searched_tenants == []


def test_rejects_product_belonging_to_another_tenant(
    db_session,
    tenants,
    dependencies,
):
    tenant_a, tenant_b = tenants

    other_tenant_product = create_product(
        db_session,
        tenant_b.id,
    )

    service, _, index_manager = dependencies

    with pytest.raises(RecommendationProductNotFoundError):
        service.retrieve_similar_products(
            db_session,
            tenant_a.id,
            other_tenant_product.id,
        )

    assert index_manager.searched_tenants == []


@pytest.mark.parametrize(
    "tenant_id",
    ["invalid-tenant-id", None],
)
def test_rejects_invalid_tenant_id(
    db_session,
    dependencies,
    tenant_id,
):
    service, _, _ = dependencies

    with pytest.raises(ValueError, match="Invalid tenant ID"):
        service.retrieve_similar_products(
            db_session,
            tenant_id,
            uuid4(),
        )


@pytest.mark.parametrize(
    "product_id",
    ["invalid-product-id", None],
)
def test_rejects_invalid_product_id(
    db_session,
    tenants,
    dependencies,
    product_id,
):
    tenant_a, _ = tenants
    service, _, _ = dependencies

    with pytest.raises(ValueError, match="Invalid product ID"):
        service.retrieve_similar_products(
            db_session,
            tenant_a.id,
            product_id,
        )


@pytest.mark.parametrize(
    "limit",
    [0, -1, 101, True, 1.5, "10"],
)
def test_rejects_invalid_limit(
    db_session,
    tenants,
    dependencies,
    limit,
):
    tenant_a, _ = tenants

    source_product = create_product(
        db_session,
        tenant_a.id,
    )

    service, _, _ = dependencies

    with pytest.raises(
        ValueError,
        match="Limit must be between 1 and 100",
    ):
        service.retrieve_similar_products(
            db_session,
            tenant_a.id,
            source_product.id,
            limit=limit,
        )


def test_expands_search_when_source_product_is_excluded(
    db_session,
    tenants,
    dependencies,
):
    tenant_a, _ = tenants

    source_product = create_product(
        db_session,
        tenant_a.id,
        title="Wireless headphones",
    )

    product_a = create_product(
        db_session,
        tenant_a.id,
        title="Bluetooth headphones",
    )

    product_b = create_product(
        db_session,
        tenant_a.id,
        title="Wireless earbuds",
    )

    product_c = create_product(
        db_session,
        tenant_a.id,
        title="Audio headset",
    )

    service, _, index_manager = dependencies

    index_manager.product_count = 4
    index_manager.results = [
        (source_product.id, 1.00),
        (product_a.id, 0.95),
        (product_b.id, 0.90),
        (product_c.id, 0.85),
    ]

    results = service.retrieve_similar_products(
        db_session,
        tenant_a.id,
        source_product.id,
        limit=2,
    )

    assert [product.id for product, _ in results] == [
        product_a.id,
        product_b.id,
    ]

    assert index_manager.search_limits == [2, 4]
