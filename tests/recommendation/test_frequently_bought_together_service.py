
from uuid import uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.database.base import Base
from bamo.database.models import Product, Tenant
from bamo.recommendation.service import RecommendationService


class FakeEmbeddingService:
    dimension = 3

    def encode(self, texts, batch_size=32):
        raise AssertionError(
            "Embedding should not be used by FBBT retrieval."
        )


class FakeIndexManager:
    dimension = 3


class FakeFBBTRepository:
    def __init__(self, results=None):
        self.results = results or []
        self.calls = []

    def __call__(
        self,
        *,
        db,
        tenant_id,
        product_id,
        limit,
        min_support,
    ):
        self.calls.append(
            {
                "db": db,
                "tenant_id": tenant_id,
                "product_id": product_id,
                "limit": limit,
                "min_support": min_support,
            }
        )
        return self.results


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
def tenant(db_session):
    tenant = Tenant(
        name="FBBT Test Tenant",
        slug=f"fbbt-test-{uuid4().hex[:8]}",
    )

    db_session.add(tenant)
    db_session.flush()

    return tenant


def create_product(db_session, tenant_id, title="Test product"):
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
        is_active=True,
    )

    db_session.add(product)
    db_session.flush()

    return product


def create_service(repository):
    return RecommendationService(
        embedding_service=FakeEmbeddingService(),
        index_manager=FakeIndexManager(),
        fbbt_repository=repository,
    )


def test_retrieves_frequently_bought_together_products(
    db_session,
    tenant,
):
    target = create_product(
        db_session,
        tenant.id,
        title="Laptop",
    )
    companion = create_product(
        db_session,
        tenant.id,
        title="Laptop bag",
    )

    repository = FakeFBBTRepository(
        results=[(companion, 5)],
    )
    service = create_service(repository)

    results = service.retrieve_frequently_bought_together(
        db=db_session,
        tenant_id=tenant.id,
        product_id=target.id,
        limit=8,
        min_support=3,
    )

    assert results == [(companion, 5)]
    assert len(repository.calls) == 1

    call = repository.calls[0]

    assert call["db"] is db_session
    assert call["tenant_id"] == tenant.id
    assert call["product_id"] == target.id
    assert call["limit"] == 8
    assert call["min_support"] == 3


def test_returns_empty_when_no_purchase_associations_exist(
    db_session,
    tenant,
):
    target = create_product(db_session, tenant.id)

    repository = FakeFBBTRepository(results=[])
    service = create_service(repository)

    results = service.retrieve_frequently_bought_together(
        db=db_session,
        tenant_id=tenant.id,
        product_id=target.id,
    )

    assert results == []


def test_uses_default_limit_and_minimum_support(
    db_session,
    tenant,
):
    target = create_product(db_session, tenant.id)

    repository = FakeFBBTRepository()
    service = create_service(repository)

    service.retrieve_frequently_bought_together(
        db=db_session,
        tenant_id=tenant.id,
        product_id=target.id,
    )

    call = repository.calls[0]

    assert call["limit"] == 10
    assert call["min_support"] == 2


@pytest.mark.parametrize(
    ("tenant_id", "product_id", "message"),
    [
        ("invalid-tenant", uuid4(), "Invalid tenant ID"),
        (uuid4(), "invalid-product", "Invalid product ID"),
    ],
)
def test_rejects_invalid_identifiers(
    db_session,
    tenant_id,
    product_id,
    message,
):
    service = create_service(FakeFBBTRepository())

    with pytest.raises(ValueError, match=message):
        service.retrieve_frequently_bought_together(
            db=db_session,
            tenant_id=tenant_id,
            product_id=product_id,
        )


@pytest.mark.parametrize(
    "limit",
    [0, -1, 101, True, 1.5, "10"],
)
def test_rejects_invalid_limit(
    db_session,
    tenant,
    limit,
):
    service = create_service(FakeFBBTRepository())

    with pytest.raises(
        ValueError,
        match="Limit must be between 1 and 100",
    ):
        service.retrieve_frequently_bought_together(
            db=db_session,
            tenant_id=tenant.id,
            product_id=uuid4(),
            limit=limit,
        )


@pytest.mark.parametrize(
    "min_support",
    [0, -1, True, 1.5, "2"],
)
def test_rejects_invalid_minimum_support(
    db_session,
    tenant,
    min_support,
):
    service = create_service(FakeFBBTRepository())

    with pytest.raises(
        ValueError,
        match="Minimum support must be a positive integer",
    ):
        service.retrieve_frequently_bought_together(
            db=db_session,
            tenant_id=tenant.id,
            product_id=uuid4(),
            min_support=min_support,
        )
