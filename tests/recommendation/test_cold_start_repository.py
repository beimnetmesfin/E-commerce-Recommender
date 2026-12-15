
from uuid import UUID, uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.database.base import Base
from bamo.database.models import Product, Tenant
from bamo.catalog.repository import list_active_products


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
    product_id=None,
):
    product = Product(
        id=product_id or uuid4(),
        tenant_id=tenant_id,
        external_id=str(uuid4()),
        title="Test product",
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


def test_returns_only_active_products(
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

    results = list_active_products(
        db_session,
        tenant_a.id,
    )

    assert [product.id for product in results] == [
        active_product.id
    ]


def test_returns_only_requested_tenant_products(
    db_session,
    tenants,
):
    tenant_a, tenant_b = tenants

    product_a = create_product(
        db_session,
        tenant_a.id,
    )

    create_product(
        db_session,
        tenant_b.id,
    )

    results = list_active_products(
        db_session,
        tenant_a.id,
    )

    assert [product.id for product in results] == [
        product_a.id
    ]


def test_excludes_requested_product_ids(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    product_a = create_product(
        db_session,
        tenant_a.id,
    )

    product_b = create_product(
        db_session,
        tenant_a.id,
    )

    results = list_active_products(
        db_session,
        tenant_a.id,
        exclude_product_ids={product_a.id},
    )

    assert [product.id for product in results] == [
        product_b.id
    ]


def test_respects_result_limit(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    for _ in range(3):
        create_product(db_session, tenant_a.id)

    results = list_active_products(
        db_session,
        tenant_a.id,
        limit=2,
    )

    assert len(results) == 2


def test_respects_offset(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    product_ids = sorted([uuid4(), uuid4(), uuid4()])

    for product_id in product_ids:
        create_product(
            db_session,
            tenant_a.id,
            product_id=product_id,
        )

    results = list_active_products(
        db_session,
        tenant_a.id,
        limit=3,
        offset=1,
    )

    assert len(results) == 2


def test_returns_empty_list_when_no_active_products(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    create_product(
        db_session,
        tenant_a.id,
        active=False,
    )

    results = list_active_products(
        db_session,
        tenant_a.id,
    )

    assert results == []


@pytest.mark.parametrize(
    "limit",
    [0, -1, 101, True, 1.5, "10"],
)
def test_rejects_invalid_limit(
    db_session,
    tenants,
    limit,
):
    tenant_a, _ = tenants

    with pytest.raises(
        ValueError,
        match="Limit must be between 1 and 100",
    ):
        list_active_products(
            db_session,
            tenant_a.id,
            limit=limit,
        )


@pytest.mark.parametrize(
    "offset",
    [-1, True, 1.5, "10"],
)
def test_rejects_invalid_offset(
    db_session,
    tenants,
    offset,
):
    tenant_a, _ = tenants

    with pytest.raises(
        ValueError,
        match="Offset must be a non-negative integer",
    ):
        list_active_products(
            db_session,
            tenant_a.id,
            offset=offset,
        )


def test_rejects_invalid_tenant_id(
    db_session,
):
    with pytest.raises(
        ValueError,
        match="Invalid tenant ID",
    ):
        list_active_products(
            db_session,
            "not-a-uuid",
        )


def test_rejects_invalid_excluded_product_ids(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    with pytest.raises(
        ValueError,
        match="Excluded product IDs must be a set",
    ):
        list_active_products(
            db_session,
            tenant_a.id,
            exclude_product_ids=[uuid4()],
        )


def test_rejects_non_uuid_excluded_product_id(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    with pytest.raises(
        ValueError,
        match="Invalid excluded product ID",
    ):
        list_active_products(
            db_session,
            tenant_a.id,
            exclude_product_ids={"not-a-uuid"},
        )
