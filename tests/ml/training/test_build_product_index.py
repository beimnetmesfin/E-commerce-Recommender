
from uuid import uuid4

import numpy as np
import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.database.base import Base
from bamo.database.models import Product, Tenant
from bamo.ml.training.build_product_index import (
    build_tenant_product_index,
)


class FakeEmbeddingService:
    """Deterministic embedding service for tests."""

    dimension = 3

    def __init__(self):
        self.encoded_batches = []

    def encode(self, texts, batch_size=32):
        self.encoded_batches.append(list(texts))

        embeddings = np.zeros(
            (len(texts), self.dimension),
            dtype=np.float32,
        )

        for index in range(len(texts)):
            embeddings[index] = [
                1.0,
                float(index + 1),
                0.5,
            ]

        norms = np.linalg.norm(
            embeddings,
            axis=1,
            keepdims=True,
        )

        return embeddings / norms


@pytest.fixture
def db_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(engine)

    TestingSession = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    with TestingSession() as session:
        yield session

    Base.metadata.drop_all(engine)
    engine.dispose()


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


def create_product(
    db_session,
    tenant_id,
    *,
    active=True,
    stock=10,
):
    product = Product(
        tenant_id=tenant_id,
        external_id=str(uuid4()),
        title="Test product",
        description="Product description",
        category="Electronics",
        subcategory="Accessories",
        price=100,
        currency="ETB",
        stock=stock,
        is_active=active,
    )

    db_session.add(product)
    db_session.flush()

    return product


def test_build_tenant_index(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    products = [
        create_product(db_session, tenant_a.id)
        for _ in range(5)
    ]

    embedding_service = FakeEmbeddingService()

    result = build_tenant_product_index(
        db=db_session,
        tenant_id=tenant_a.id,
        embedding_service=embedding_service,
        batch_size=2,
    )

    assert result.tenant_id == tenant_a.id
    assert result.product_count == 5
    assert result.batches_processed == 3

    assert result.index_manager.is_tenant_loaded(
        tenant_a.id
    )

    assert len(embedding_service.encoded_batches) == 3

    assert (
        result.index_manager._tenant_indexes[
            tenant_a.id
        ].store.ntotal
        == 5
    )

    assert len(products) == 5


def test_build_index_is_tenant_isolated(
    db_session,
    tenants,
):
    tenant_a, tenant_b = tenants

    product_a = create_product(db_session, tenant_a.id)
    create_product(db_session, tenant_b.id)

    result = build_tenant_product_index(
        db=db_session,
        tenant_id=tenant_a.id,
        embedding_service=FakeEmbeddingService(),
    )

    tenant_index = result.index_manager._tenant_indexes[
        tenant_a.id
    ]

    assert product_a.id in tenant_index.product_to_vector_id
    assert len(tenant_index.product_to_vector_id) == 1


def test_build_index_includes_zero_stock_products(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    product = create_product(
        db_session,
        tenant_a.id,
        stock=0,
    )

    result = build_tenant_product_index(
        db=db_session,
        tenant_id=tenant_a.id,
        embedding_service=FakeEmbeddingService(),
    )

    tenant_index = result.index_manager._tenant_indexes[
        tenant_a.id
    ]

    assert product.id in tenant_index.product_to_vector_id


def test_build_index_excludes_inactive_products(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    active_product = create_product(
        db_session,
        tenant_a.id,
        active=True,
    )

    create_product(
        db_session,
        tenant_a.id,
        active=False,
    )

    result = build_tenant_product_index(
        db=db_session,
        tenant_id=tenant_a.id,
        embedding_service=FakeEmbeddingService(),
    )

    tenant_index = result.index_manager._tenant_indexes[
        tenant_a.id
    ]

    assert len(tenant_index.product_to_vector_id) == 1
    assert active_product.id in tenant_index.product_to_vector_id


def test_build_index_rejects_empty_catalog(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    with pytest.raises(ValueError, match="no active products"):
        build_tenant_product_index(
            db=db_session,
            tenant_id=tenant_a.id,
            embedding_service=FakeEmbeddingService(),
        )


def test_invalid_tenant_id_is_rejected(db_session):
    with pytest.raises(ValueError, match="tenant_id"):
        build_tenant_product_index(
            db=db_session,
            tenant_id="invalid-tenant",
            embedding_service=FakeEmbeddingService(),
        )


@pytest.mark.parametrize("batch_size", [0, -1, True, 1.5])
def test_invalid_batch_size_is_rejected(
    db_session,
    tenants,
    batch_size,
):
    tenant_a, _ = tenants

    with pytest.raises(ValueError, match="batch_size"):
        build_tenant_product_index(
            db=db_session,
            tenant_id=tenant_a.id,
            embedding_service=FakeEmbeddingService(),
            batch_size=batch_size,
        )


def test_failed_embedding_does_not_return_partial_index(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    create_product(db_session, tenant_a.id)

    class FailingEmbeddingService:
        dimension = 3

        def encode(self, texts, batch_size=32):
            raise RuntimeError("Simulated embedding failure")

    with pytest.raises(
        RuntimeError,
        match="Simulated embedding failure",
    ):
        build_tenant_product_index(
            db=db_session,
            tenant_id=tenant_a.id,
            embedding_service=FailingEmbeddingService(),
        )


def test_build_does_not_modify_existing_manager(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    product = create_product(db_session, tenant_a.id)

    from bamo.ml.vector_store.index_manager import IndexManager

    existing_manager = IndexManager(dimension=3)

    existing_manager.add_products(
        tenant_id=tenant_a.id,
        product_ids=[uuid4()],
        embeddings=np.array(
            [[1.0, 0.0, 0.0]],
            dtype=np.float32,
        ),
    )

    original_count = (
        existing_manager._tenant_indexes[
            tenant_a.id
        ].store.ntotal
    )

    result = build_tenant_product_index(
        db=db_session,
        tenant_id=tenant_a.id,
        embedding_service=FakeEmbeddingService(),
    )

    assert result.index_manager is not existing_manager

    assert (
        existing_manager._tenant_indexes[
            tenant_a.id
        ].store.ntotal
        == original_count
    )

    assert product.id not in (
        existing_manager._tenant_indexes[
            tenant_a.id
        ].product_to_vector_id
    )


def test_built_index_can_search_products(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    product = create_product(db_session, tenant_a.id)

    result = build_tenant_product_index(
        db=db_session,
        tenant_id=tenant_a.id,
        embedding_service=FakeEmbeddingService(),
    )

    query = np.array(
        [[1.0, 1.0, 0.5]],
        dtype=np.float32,
    )

    recommendations = result.index_manager.search(
        tenant_id=tenant_a.id,
        query_embeddings=query,
        k=1,
    )

    assert len(recommendations) == 1
    assert recommendations[0][0][0] == product.id
