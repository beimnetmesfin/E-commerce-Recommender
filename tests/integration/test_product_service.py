
from decimal import Decimal

import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.database.base import Base
from bamo.database.models.tenant import Tenant
from bamo.database.models.product import Product

from bamo.catalog.service import (
    create_product,
    get_product,
    list_products,
    update_product,
    delete_product,
    count_products,
    ProductAlreadyExistsError,
    ProductNotFoundError,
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
    tenant_a = Tenant(name="Company A", slug="company-a")
    tenant_b = Tenant(name="Company B", slug="company-b")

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


# --------------------------------------------------
# CREATE PRODUCT TESTS
# --------------------------------------------------

def test_create_product_commits_to_database(db_session, two_tenants):
    tenant_a, _ = two_tenants

    product = create_product(
        db_session,
        tenant_a.id,
        product_data(),
    )

    stored_product = db_session.scalar(
        select(Product).where(Product.id == product.id)
    )

    assert stored_product is not None
    assert stored_product.tenant_id == tenant_a.id
    assert stored_product.external_id == "SKU-001"


def test_create_duplicate_product_raises_error(db_session, two_tenants):
    tenant_a, _ = two_tenants

    create_product(db_session, tenant_a.id, product_data())

    with pytest.raises(ProductAlreadyExistsError):
        create_product(db_session, tenant_a.id, product_data())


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


# --------------------------------------------------
# GET PRODUCT TESTS
# --------------------------------------------------

def test_get_product_successfully(db_session, two_tenants):
    tenant_a, _ = two_tenants

    created = create_product(
        db_session,
        tenant_a.id,
        product_data(),
    )

    result = get_product(
        db_session,
        tenant_a.id,
        created.id,
    )

    assert result.id == created.id
    assert result.title == "Test Product"


def test_get_missing_product_raises_error(db_session, two_tenants):
    tenant_a, _ = two_tenants

    from uuid import uuid4

    with pytest.raises(ProductNotFoundError):
        get_product(db_session, tenant_a.id, uuid4())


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

    with pytest.raises(ProductNotFoundError):
        get_product(db_session, tenant_a.id, product.id)


# --------------------------------------------------
# LIST AND COUNT TESTS
# --------------------------------------------------

def test_list_products_is_tenant_scoped(db_session, two_tenants):
    tenant_a, tenant_b = two_tenants

    create_product(db_session, tenant_a.id, product_data("A-001"))
    create_product(db_session, tenant_a.id, product_data("A-002"))
    create_product(db_session, tenant_b.id, product_data("B-001"))

    products = list_products(db_session, tenant_a.id)

    assert len(products) == 2
    assert all(product.tenant_id == tenant_a.id for product in products)


def test_list_products_supports_category_filter(db_session, two_tenants):
    tenant_a, _ = two_tenants

    create_product(db_session, tenant_a.id, product_data("A-001"))

    fashion = product_data("A-002")
    fashion["category"] = "Fashion"

    create_product(db_session, tenant_a.id, fashion)

    products = list_products(
        db_session,
        tenant_a.id,
        category="Fashion",
    )

    assert len(products) == 1
    assert products[0].category == "Fashion"


def test_count_products_is_tenant_scoped(db_session, two_tenants):
    tenant_a, tenant_b = two_tenants

    create_product(db_session, tenant_a.id, product_data("A-001"))
    create_product(db_session, tenant_a.id, product_data("A-002"))
    create_product(db_session, tenant_b.id, product_data("B-001"))

    assert count_products(db_session, tenant_a.id) == 2
    assert count_products(db_session, tenant_b.id) == 1


# --------------------------------------------------
# UPDATE PRODUCT TESTS
# --------------------------------------------------

def test_update_product_successfully(db_session, two_tenants):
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
        {
            "title": "Updated Product",
            "price": Decimal("250.00"),
        },
    )

    assert updated.title == "Updated Product"
    assert updated.price == Decimal("250.00")


def test_update_missing_product_raises_error(db_session, two_tenants):
    from uuid import uuid4

    tenant_a, _ = two_tenants

    with pytest.raises(ProductNotFoundError):
        update_product(
            db_session,
            tenant_a.id,
            uuid4(),
            {"title": "Updated Product"},
        )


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

    with pytest.raises(ProductNotFoundError):
        update_product(
            db_session,
            tenant_a.id,
            product.id,
            {"title": "Unauthorized Update"},
        )

    assert product.title == "Test Product"


def test_empty_update_is_rejected(db_session, two_tenants):
    tenant_a, _ = two_tenants

    product = create_product(
        db_session,
        tenant_a.id,
        product_data(),
    )

    with pytest.raises(ValueError):
        update_product(
            db_session,
            tenant_a.id,
            product.id,
            {},
        )


def test_failed_update_rolls_back_transaction(
    db_session,
    two_tenants,
    monkeypatch,
):
    import bamo.catalog.service as product_service

    tenant_a, _ = two_tenants

    product = create_product(
        db_session,
        tenant_a.id,
        product_data(),
    )

    def failing_update(*args, **kwargs):
        product.title = "Temporary Change"
        db_session.flush()
        raise RuntimeError("Simulated database failure")

    monkeypatch.setattr(
        product_service,
        "repository_update_product",
        failing_update,
    )

    with pytest.raises(RuntimeError):
        update_product(
            db_session,
            tenant_a.id,
            product.id,
            {"title": "Updated Product"},
        )

    db_session.expire_all()

    stored_product = db_session.scalar(
        select(Product).where(Product.id == product.id)
    )

    assert stored_product.title == "Test Product"


# --------------------------------------------------
# DELETE PRODUCT TESTS
# --------------------------------------------------

def test_delete_product_successfully(db_session, two_tenants):
    tenant_a, _ = two_tenants

    product = create_product(
        db_session,
        tenant_a.id,
        product_data(),
    )

    delete_product(db_session, tenant_a.id, product.id)

    with pytest.raises(ProductNotFoundError):
        get_product(db_session, tenant_a.id, product.id)


def test_delete_missing_product_raises_error(db_session, two_tenants):
    from uuid import uuid4

    tenant_a, _ = two_tenants

    with pytest.raises(ProductNotFoundError):
        delete_product(db_session, tenant_a.id, uuid4())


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

    with pytest.raises(ProductNotFoundError):
        delete_product(db_session, tenant_a.id, product.id)

    assert get_product(db_session, tenant_b.id, product.id).id == product.id

# --------------------------------------------------
# TENANT PRODUCT QUOTA TESTS
# --------------------------------------------------

def test_create_product_allows_products_up_to_tenant_quota(
    db_session,
    two_tenants,
):
    tenant_a, _ = two_tenants
    tenant_a.max_products = 2
    db_session.flush()

    create_product(db_session, tenant_a.id, product_data("QUOTA-001"))
    create_product(db_session, tenant_a.id, product_data("QUOTA-002"))

    assert count_products(db_session, tenant_a.id) == 2


def test_create_product_rejects_product_over_tenant_quota(
    db_session,
    two_tenants,
):
    from bamo.catalog.service import TenantQuotaExceededError

    tenant_a, _ = two_tenants
    tenant_a.max_products = 1
    db_session.flush()

    create_product(db_session, tenant_a.id, product_data("QUOTA-001"))

    with pytest.raises(TenantQuotaExceededError) as exc_info:
        create_product(db_session, tenant_a.id, product_data("QUOTA-002"))

    assert exc_info.value.max_products == 1
    assert count_products(db_session, tenant_a.id) == 1


def test_product_quota_is_independent_between_tenants(
    db_session,
    two_tenants,
):
    from bamo.catalog.service import TenantQuotaExceededError

    tenant_a, tenant_b = two_tenants
    tenant_a.max_products = 1
    tenant_b.max_products = 2
    db_session.flush()

    create_product(db_session, tenant_a.id, product_data("A-001"))
    create_product(db_session, tenant_b.id, product_data("B-001"))
    create_product(db_session, tenant_b.id, product_data("B-002"))

    with pytest.raises(TenantQuotaExceededError):
        create_product(db_session, tenant_a.id, product_data("A-002"))

    assert count_products(db_session, tenant_a.id) == 1
    assert count_products(db_session, tenant_b.id) == 2


def test_duplicate_product_still_reports_duplicate_at_quota(
    db_session,
    two_tenants,
):
    tenant_a, _ = two_tenants
    tenant_a.max_products = 1
    db_session.flush()

    create_product(db_session, tenant_a.id, product_data("QUOTA-001"))

    with pytest.raises(ProductAlreadyExistsError):
        create_product(db_session, tenant_a.id, product_data("QUOTA-001"))


def test_quota_rejection_does_not_create_product_or_sync_job(
    db_session,
    two_tenants,
):
    from bamo.catalog.service import TenantQuotaExceededError
    from bamo.database.models.index_sync_job import IndexSyncJob

    tenant_a, _ = two_tenants
    tenant_a.max_products = 1
    db_session.flush()

    create_product(db_session, tenant_a.id, product_data("QUOTA-001"))

    jobs_before = db_session.scalar(
        select(IndexSyncJob).where(
            IndexSyncJob.tenant_id == tenant_a.id
        ).count()
    ) if False else None

    with pytest.raises(TenantQuotaExceededError):
        create_product(db_session, tenant_a.id, product_data("QUOTA-002"))

    products = db_session.scalars(
        select(Product).where(Product.tenant_id == tenant_a.id)
    ).all()

    jobs = db_session.scalars(
        select(IndexSyncJob).where(IndexSyncJob.tenant_id == tenant_a.id)
    ).all()

    assert len(products) == 1
    assert len(jobs) == 1
    assert products[0].external_id == "QUOTA-001"
