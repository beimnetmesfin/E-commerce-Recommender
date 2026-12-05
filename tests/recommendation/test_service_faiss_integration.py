
from uuid import uuid4

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.database.base import Base
from bamo.database.models import Product, Tenant
from bamo.ml.vector_store.index_manager import IndexManager
from bamo.recommendation.service import RecommendationService


class FakeEmbeddingService:
    """Return a deterministic query embedding for integration tests."""

    dimension = 3

    def encode(self, texts, batch_size=32):
        assert len(texts) == 1

        return np.asarray(
            [[1.0, 0.0, 0.0]],
            dtype=np.float32,
        )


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
        name="Integration Store A",
        slug=f"integration-a-{uuid4().hex[:8]}",
    )

    tenant_b = Tenant(
        name="Integration Store B",
        slug=f"integration-b-{uuid4().hex[:8]}",
    )

    db_session.add_all([tenant_a, tenant_b])
    db_session.flush()

    return tenant_a, tenant_b


@pytest.fixture
def index_manager(tmp_path):
    return IndexManager(
        dimension=3,
        storage_dir=tmp_path / "tenant_indexes",
    )


def create_product(
    db_session,
    tenant_id,
    *,
    title,
    active=True,
):
    product = Product(
        tenant_id=tenant_id,
        external_id=str(uuid4()),
        title=title,
        description="Integration test product",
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


def test_real_faiss_recommendation_pipeline_is_tenant_isolated(
    db_session,
    session_factory,
    tenants,
    index_manager,
):
    tenant_a, tenant_b = tenants

    product_a = create_product(
        db_session,
        tenant_a.id,
        title="Tenant A Headphones",
    )

    product_b = create_product(
        db_session,
        tenant_b.id,
        title="Tenant B Headphones",
    )

    inactive_product_a = create_product(
        db_session,
        tenant_a.id,
        title="Inactive Tenant A Headphones",
        active=False,
    )

    db_session.commit()

    # Publish tenant A's index.
    # Intentionally include tenant B's product ID to verify
    # database-level tenant filtering as an additional safeguard.
    index_manager.replace_tenant_index(
        tenant_a.id,
        [
            product_a.id,
            product_b.id,
            inactive_product_a.id,
        ],
        np.asarray(
            [
                [1.0, 0.0, 0.0],
                [0.8, 0.2, 0.0],
                [0.7, 0.3, 0.0],
            ],
            dtype=np.float32,
        ),
    )

    # Publish an independent index for tenant B.
    index_manager.replace_tenant_index(
        tenant_b.id,
        [product_b.id],
        np.asarray(
            [[1.0, 0.0, 0.0]],
            dtype=np.float32,
        ),
    )

    service = RecommendationService(
        embedding_service=FakeEmbeddingService(),
        index_manager=index_manager,
        session_factory=session_factory,
    )

    # Tenant A must receive only its own active product.
    results_a = service.retrieve_candidates(
        db=db_session,
        tenant_id=tenant_a.id,
        query="wireless headphones",
        limit=10,
    )

    assert [product.id for product, _ in results_a] == [
        product_a.id,
    ]

    assert results_a[0][0].tenant_id == tenant_a.id
    assert results_a[0][1] == pytest.approx(1.0)

    # Tenant B must independently receive its own product.
    results_b = service.retrieve_candidates(
        db=db_session,
        tenant_id=tenant_b.id,
        query="wireless headphones",
        limit=10,
    )

    assert [product.id for product, _ in results_b] == [
        product_b.id,
    ]

    assert results_b[0][0].tenant_id == tenant_b.id
    assert results_b[0][1] == pytest.approx(1.0)

    # Both tenant indexes must remain independently loaded.
    assert index_manager.is_tenant_loaded(tenant_a.id)
    assert index_manager.is_tenant_loaded(tenant_b.id)
