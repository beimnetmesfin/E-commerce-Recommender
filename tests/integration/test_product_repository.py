
from decimal import Decimal
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.database.base import Base
from bamo.database.models.tenant import Tenant
from bamo.database.models.product import Product
from bamo.catalog.repository import (
    create_product,
    get_product_by_id,
    get_product_by_external_id,
    list_products,
    update_product,
    delete_product,
    count_products,
)


@pytest.fixture
def db_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(connection, record):
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=engine)

    testing_session = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    with testing_session() as session:
        yield session

    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture
def two_tenants(db_session):
    tenant_a = Tenant(
        name="Company A",
        slug="company-a",
    )

    tenant_b = Tenant(
        name="Company B",
        slug="company-b",
    )

    db_session.add_all([tenant_a, tenant_b])
    db_session.flush()

    return tenant_a, tenant_b


def product_data(external_id="SKU-001"):
    return {
        "external_id": external_id,
        "title": "Test Product",
        "description": "Test description",
        "category": "Electronics",
        "subcategory": "Accessories",
        "price": Decimal("100.50"),
        "currency": "ETB",
        "stock": 20,
    }


def test_create_product(db_session, two_tenants):
    tenant_a, _ = two_tenants

    product = create_product(
        db=db_session,
        tenant_id=tenant_a.id,
        product_data=product_data(),
    )

    assert product.id is not None
    assert product.tenant_id == tenant_a.id
    assert product.external_id == "SKU-001"


def test_get_product_by_id(db_session, two_tenants):
    tenant_a, _ = two_tenants

    product = create_product(
        db_session,
        tenant_a.id,
        product_data(),
    )

    result = get_product_by_id(
        db_session,
        tenant_a.id,
        product.id,
    )

    assert result is not None
    assert result.id == product.id


def test_tenant_cannot_get_another_tenants_product(
    db_session,
    two_tenants,
):
    tenant_a, tenant_b = two_tenants

    product = create_product(
        db_session,
        tenant_b.id,
        product_data(),
    )

    result = get_product_by_id(
        db_session,
        tenant_a.id,
        product.id,
    )

    assert result is None


def test_get_product_by_external_id(db_session, two_tenants):
    tenant_a, _ = two_tenants

    create_product(
        db_session,
        tenant_a.id,
        product_data(),
    )

    result = get_product_by_external_id(
        db_session,
        tenant_a.id,
        "SKU-001",
    )

    assert result is not None
    assert result.external_id == "SKU-001"


def test_same_external_id_allowed_for_different_tenants(
    db_session,
    two_tenants,
):
    tenant_a, tenant_b = two_tenants

    product_a = create_product(
        db_session,
        tenant_a.id,
        product_data("SHARED-001"),
    )

    product_b = create_product(
        db_session,
        tenant_b.id,
        product_data("SHARED-001"),
    )

    assert product_a.id != product_b.id
    assert product_a.tenant_id != product_b.tenant_id


def test_list_products_only_returns_tenant_products(
    db_session,
    two_tenants,
):
    tenant_a, tenant_b = two_tenants

    create_product(
        db_session,
        tenant_a.id,
        product_data("A-001"),
    )

    create_product(
        db_session,
        tenant_a.id,
        product_data("A-002"),
    )

    create_product(
        db_session,
        tenant_b.id,
        product_data("B-001"),
    )

    products = list_products(
        db_session,
        tenant_a.id,
    )

    assert len(products) == 2
    assert all(
        product.tenant_id == tenant_a.id
        for product in products
    )


def test_list_products_supports_category_filter(
    db_session,
    two_tenants,
):
    tenant_a, _ = two_tenants

    create_product(
        db_session,
        tenant_a.id,
        product_data("A-001"),
    )

    fashion_data = product_data("A-002")
    fashion_data["category"] = "Fashion"

    create_product(
        db_session,
        tenant_a.id,
        fashion_data,
    )

    products = list_products(
        db_session,
        tenant_a.id,
        category="Fashion",
    )

    assert len(products) == 1
    assert products[0].category == "Fashion"


def test_list_products_supports_pagination(
    db_session,
    two_tenants,
):
    tenant_a, _ = two_tenants

    for index in range(3):
        create_product(
            db_session,
            tenant_a.id,
            product_data(f"SKU-{index}"),
        )

    products = list_products(
        db_session,
        tenant_a.id,
        limit=2,
        offset=1,
    )

    assert len(products) == 2


def test_update_product(db_session, two_tenants):
    tenant_a, _ = two_tenants

    product = create_product(
        db_session,
        tenant_a.id,
        product_data(),
    )

    updated = update_product(
        db_session,
        tenant_a.id,
        product.id,
        {"title": "Updated Product", "price": Decimal("250.00")},
    )

    assert updated is not None
    assert updated.title == "Updated Product"
    assert updated.price == Decimal("250.00")


def test_tenant_cannot_update_another_tenants_product(
    db_session,
    two_tenants,
):
    tenant_a, tenant_b = two_tenants

    product = create_product(
        db_session,
        tenant_b.id,
        product_data(),
    )

    updated = update_product(
        db_session,
        tenant_a.id,
        product.id,
        {"title": "Unauthorized Update"},
    )

    assert updated is None
    assert product.title == "Test Product"


def test_update_cannot_change_tenant_id(
    db_session,
    two_tenants,
):
    tenant_a, tenant_b = two_tenants

    product = create_product(
        db_session,
        tenant_a.id,
        product_data(),
    )

    updated = update_product(
        db_session,
        tenant_a.id,
        product.id,
        {"tenant_id": tenant_b.id},
    )

    assert updated is not None
    assert updated.tenant_id == tenant_a.id


def test_delete_product(db_session, two_tenants):
    tenant_a, _ = two_tenants

    product = create_product(
        db_session,
        tenant_a.id,
        product_data(),
    )

    deleted = delete_product(
        db_session,
        tenant_a.id,
        product.id,
    )

    assert deleted is True

    result = get_product_by_id(
        db_session,
        tenant_a.id,
        product.id,
    )

    assert result is None


def test_tenant_cannot_delete_another_tenants_product(
    db_session,
    two_tenants,
):
    tenant_a, tenant_b = two_tenants

    product = create_product(
        db_session,
        tenant_b.id,
        product_data(),
    )

    deleted = delete_product(
        db_session,
        tenant_a.id,
        product.id,
    )

    assert deleted is False

    assert get_product_by_id(
        db_session,
        tenant_b.id,
        product.id,
    ) is not None


def test_count_products_only_counts_tenant_products(
    db_session,
    two_tenants,
):
    tenant_a, tenant_b = two_tenants

    create_product(
        db_session,
        tenant_a.id,
        product_data("A-001"),
    )

    create_product(
        db_session,
        tenant_a.id,
        product_data("A-002"),
    )

    create_product(
        db_session,
        tenant_b.id,
        product_data("B-001"),
    )

    assert count_products(db_session, tenant_a.id) == 2
    assert count_products(db_session, tenant_b.id) == 1


def test_create_product_ignores_tenant_id_in_product_data(
    db_session,
    two_tenants,
):
    tenant_a, tenant_b = two_tenants

    data = product_data()
    data["tenant_id"] = tenant_b.id

    product = create_product(
        db_session,
        tenant_a.id,
        data,
    )

    assert product.tenant_id == tenant_a.id
