
from uuid import uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.database.base import Base
from bamo.database.models import Tenant, Product
from bamo.recommendation.repository import (
    count_indexable_products,
    list_indexable_products,
)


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
        description="Test description",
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


def test_list_indexable_products_returns_only_tenant_products(
    db_session,
    tenants,
):
    tenant_a, tenant_b = tenants

    product_a = create_product(db_session, tenant_a.id)
    create_product(db_session, tenant_b.id)

    products = list_indexable_products(
        db_session,
        tenant_a.id,
    )

    assert [product.id for product in products] == [product_a.id]


def test_list_indexable_products_excludes_inactive_products(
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

    products = list_indexable_products(
        db_session,
        tenant_a.id,
    )

    assert len(products) == 1
    assert products[0].id == active_product.id


def test_list_indexable_products_includes_zero_stock_products(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    product = create_product(
        db_session,
        tenant_a.id,
        stock=0,
    )

    products = list_indexable_products(
        db_session,
        tenant_a.id,
    )

    assert len(products) == 1
    assert products[0].id == product.id


def test_products_are_returned_in_uuid_order(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    product_ids = sorted(
        [
            uuid4(),
            uuid4(),
            uuid4(),
        ]
    )

    for product_id in reversed(product_ids):
        product = Product(
            id=product_id,
            tenant_id=tenant_a.id,
            external_id=str(uuid4()),
            title="Test product",
            price=100,
            currency="ETB",
            stock=10,
            is_active=True,
        )
        db_session.add(product)

    db_session.flush()

    products = list_indexable_products(
        db_session,
        tenant_a.id,
    )

    assert [product.id for product in products] == product_ids


def test_keyset_pagination_returns_next_batch(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    for _ in range(5):
        create_product(db_session, tenant_a.id)

    first_batch = list_indexable_products(
        db_session,
        tenant_a.id,
        limit=2,
    )

    second_batch = list_indexable_products(
        db_session,
        tenant_a.id,
        limit=2,
        after_id=first_batch[-1].id,
    )

    assert len(first_batch) == 2
    assert len(second_batch) == 2

    first_ids = {product.id for product in first_batch}
    second_ids = {product.id for product in second_batch}

    assert first_ids.isdisjoint(second_ids)
    assert second_batch[0].id > first_batch[-1].id


def test_count_matches_indexable_product_eligibility(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    create_product(db_session, tenant_a.id, active=True, stock=10)
    create_product(db_session, tenant_a.id, active=True, stock=0)
    create_product(db_session, tenant_a.id, active=False, stock=10)

    count = count_indexable_products(
        db_session,
        tenant_a.id,
    )

    assert count == 2


@pytest.mark.parametrize("limit", [0, -1, 1001])
def test_invalid_batch_size_is_rejected(
    db_session,
    tenants,
    limit,
):
    tenant_a, _ = tenants

    with pytest.raises(ValueError):
        list_indexable_products(
            db_session,
            tenant_a.id,
            limit=limit,
        )


def test_invalid_tenant_id_is_rejected(db_session):
    with pytest.raises(ValueError):
        list_indexable_products(
            db_session,
            "not-a-uuid",
        )


def test_invalid_after_id_is_rejected(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    with pytest.raises(ValueError):
        list_indexable_products(
            db_session,
            tenant_a.id,
            after_id="not-a-uuid",
        )
