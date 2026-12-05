
from decimal import Decimal
from uuid import uuid4

import numpy as np
import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.database.base import Base
from bamo.database.models import Product, Tenant
from bamo.ml.vector_store.index_manager import IndexManager
from bamo.ml.workers.tenant_index_builder import TenantIndexBuilder


class FakeEmbeddingService:
    """Generate predictable embeddings without loading a real ML model."""

    dimension = 4

    def __init__(self, should_fail=False):
        self.should_fail = should_fail
        self.encoded_texts = []
        self.batch_sizes = []

    def encode(self, texts, batch_size=32):
        if self.should_fail:
            raise RuntimeError("Simulated embedding failure")

        self.encoded_texts.extend(texts)
        self.batch_sizes.append(len(texts))

        embeddings = []

        for text in texts:
            if "Updated" in text:
                embeddings.append([1.0, 0.0, 0.0, 0.0])
            else:
                embeddings.append([0.0, 1.0, 0.0, 0.0])

        return np.asarray(embeddings, dtype=np.float32)


@pytest.fixture
def db_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(bind=engine)

    TestingSession = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    with TestingSession() as session:
        yield session

    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture
def tenant(db_session):
    company = Tenant(
        name="Test Company",
        slug="test-company",
    )

    db_session.add(company)
    db_session.commit()

    return company


@pytest.fixture
def index_manager(tmp_path):
    return IndexManager(
        dimension=4,
        storage_dir=tmp_path / "tenant_indexes",
    )


@pytest.fixture
def embedding_service():
    return FakeEmbeddingService()


@pytest.fixture
def builder(embedding_service, index_manager):
    return TenantIndexBuilder(
        embedding_service=embedding_service,
        index_manager=index_manager,
        product_batch_size=2,
        embedding_batch_size=1,
    )


def create_product(
    db_session,
    tenant_id,
    external_id,
    title,
    is_active=True,
):
    product = Product(
        tenant_id=tenant_id,
        external_id=external_id,
        title=title,
        description=f"{title} description",
        category="Electronics",
        subcategory="Accessories",
        price=Decimal("100.00"),
        currency="ETB",
        stock=10,
        is_active=is_active,
    )

    db_session.add(product)
    db_session.commit()

    return product


def test_builder_indexes_only_active_products_for_requested_tenant(
    db_session,
    tenant,
    index_manager,
    embedding_service,
    builder,
):
    second_tenant = Tenant(
        name="Second Company",
        slug="second-company",
    )

    db_session.add(second_tenant)
    db_session.commit()

    product_one = create_product(
        db_session,
        tenant.id,
        "SKU-001",
        "First Product",
    )

    product_two = create_product(
        db_session,
        tenant.id,
        "SKU-002",
        "Second Product",
    )

    inactive_product = create_product(
        db_session,
        tenant.id,
        "SKU-003",
        "Inactive Product",
        is_active=False,
    )

    other_tenant_product = create_product(
        db_session,
        second_tenant.id,
        "SKU-004",
        "Other Tenant Product",
    )

    snapshot_path = builder.build_tenant_index(
        db_session,
        tenant.id,
    )

    db_session.commit()

    assert snapshot_path.exists()

    assert len(embedding_service.encoded_texts) == 2

    results = index_manager.search(
        tenant.id,
        np.asarray([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32),
        k=10,
    )

    indexed_ids = {
        product_id
        for product_id, score in results[0]
    }

    assert indexed_ids == {
        product_one.id,
        product_two.id,
    }

    assert inactive_product.id not in indexed_ids
    assert other_tenant_product.id not in indexed_ids


def test_builder_processes_products_in_batches(
    db_session,
    tenant,
    embedding_service,
    builder,
):
    for number in range(5):
        create_product(
            db_session,
            tenant.id,
            f"SKU-{number:03d}",
            f"Product {number}",
        )

    builder.build_tenant_index(db_session, tenant.id)

    db_session.commit()

    assert len(embedding_service.encoded_texts) == 5

    # Database batches contain at most 2 products.
    # Embedding batches contain at most 1 product.
    assert embedding_service.batch_sizes == [1, 1, 1, 1, 1]


def test_builder_creates_empty_index_for_tenant_without_products(
    db_session,
    tenant,
    index_manager,
    builder,
):
    snapshot_path = builder.build_tenant_index(
        db_session,
        tenant.id,
    )

    db_session.commit()

    assert snapshot_path.exists()
    assert index_manager.is_tenant_loaded(tenant.id)

    results = index_manager.search(
        tenant.id,
        np.asarray([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32),
        k=5,
    )

    assert results == []


def test_builder_replaces_existing_tenant_index(
    db_session,
    tenant,
    index_manager,
    builder,
):
    old_product_id = uuid4()

    index_manager.upsert_products(
        tenant.id,
        [old_product_id],
        np.asarray(
            [[1.0, 0.0, 0.0, 0.0]],
            dtype=np.float32,
        ),
    )

    index_manager.save_tenant(tenant.id)

    new_product = create_product(
        db_session,
        tenant.id,
        "SKU-NEW",
        "New Product",
    )

    builder.build_tenant_index(db_session, tenant.id)

    db_session.commit()

    results = index_manager.search(
        tenant.id,
        np.asarray([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32),
        k=10,
    )

    indexed_ids = {
        product_id
        for product_id, score in results[0]
    }

    assert indexed_ids == {new_product.id}
    assert old_product_id not in indexed_ids


def test_embedding_failure_preserves_existing_index(
    db_session,
    tenant,
    index_manager,
):
    old_product_id = uuid4()

    old_embedding = np.asarray(
        [[1.0, 0.0, 0.0, 0.0]],
        dtype=np.float32,
    )

    index_manager.upsert_products(
        tenant.id,
        [old_product_id],
        old_embedding,
    )

    index_manager.save_tenant(tenant.id)

    create_product(
        db_session,
        tenant.id,
        "SKU-NEW",
        "New Product",
    )

    failing_service = FakeEmbeddingService(should_fail=True)

    failing_builder = TenantIndexBuilder(
        embedding_service=failing_service,
        index_manager=index_manager,
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated embedding failure",
    ):
        failing_builder.build_tenant_index(
            db_session,
            tenant.id,
        )

    # Release the transaction after the failed build.
    db_session.rollback()

    # The previous index must still be available.
    results = index_manager.search(
        tenant.id,
        old_embedding,
        k=1,
    )

    assert results[0][0][0] == old_product_id
    assert results[0][0][1] == pytest.approx(1.0)
