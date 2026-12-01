
import pytest

from decimal import Decimal
from uuid import uuid4

from sqlalchemy import create_engine, event, select, func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.database.base import Base
from bamo.database.models import Product, Tenant


@pytest.fixture
def db_session():
    """Create an isolated SQLite database for Product model tests."""

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    # SQLite disables foreign-key enforcement by default.
    # Enable it so our foreign-key tests are meaningful.
    @event.listens_for(engine, "connect")
    def enable_foreign_keys(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=engine)

    TestingSessionLocal = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    with TestingSessionLocal() as session:
        yield session

    Base.metadata.drop_all(bind=engine)
    engine.dispose()


def create_test_tenant(db_session, slug):
    """Create and persist a tenant for Product tests."""

    tenant = Tenant(
        name=f"{slug} Store",
        slug=slug,
    )

    db_session.add(tenant)
    db_session.commit()

    return tenant


def create_test_product(
    db_session,
    tenant_id,
    external_id="product-001",
    title="Test Product",
    price=Decimal("100.00"),
    stock=10,
):
    """Create and persist a Product."""

    product = Product(
        tenant_id=tenant_id,
        external_id=external_id,
        title=title,
        price=price,
        currency="ETB",
        stock=stock,
    )

    db_session.add(product)
    db_session.commit()

    return product


def test_tenant_can_own_multiple_products(db_session):
    tenant = create_test_tenant(
        db_session,
        "electronics-store",
    )

    first_product = create_test_product(
        db_session,
        tenant.id,
        external_id="phone-001",
        title="Smartphone",
    )

    second_product = create_test_product(
        db_session,
        tenant.id,
        external_id="laptop-001",
        title="Laptop",
    )

    products = db_session.scalars(
        select(Product).where(
            Product.tenant_id == tenant.id
        )
    ).all()

    assert len(products) == 2
    assert first_product.tenant_id == tenant.id
    assert second_product.tenant_id == tenant.id


def test_different_tenants_can_use_same_external_id(db_session):
    first_tenant = create_test_tenant(
        db_session,
        "electronics-store",
    )

    second_tenant = create_test_tenant(
        db_session,
        "fashion-store",
    )

    first_product = create_test_product(
        db_session,
        first_tenant.id,
        external_id="product-001",
    )

    second_product = create_test_product(
        db_session,
        second_tenant.id,
        external_id="product-001",
    )

    assert first_product.external_id == second_product.external_id
    assert first_product.tenant_id != second_product.tenant_id


def test_duplicate_external_id_within_same_tenant_is_rejected(
    db_session,
):
    tenant = create_test_tenant(
        db_session,
        "electronics-store",
    )

    create_test_product(
        db_session,
        tenant.id,
        external_id="product-001",
    )

    duplicate_product = Product(
        tenant_id=tenant.id,
        external_id="product-001",
        title="Duplicate Product",
        price=Decimal("200.00"),
        currency="ETB",
        stock=5,
    )

    db_session.add(duplicate_product)

    with pytest.raises(IntegrityError):
        db_session.commit()

    db_session.rollback()

    product_count = db_session.scalar(
        select(func.count()).select_from(Product)
    )

    assert product_count == 1


def test_negative_product_price_is_rejected(db_session):
    tenant = create_test_tenant(
        db_session,
        "electronics-store",
    )

    product = Product(
        tenant_id=tenant.id,
        external_id="negative-price-product",
        title="Invalid Product",
        price=Decimal("-10.00"),
        currency="ETB",
        stock=5,
    )

    db_session.add(product)

    with pytest.raises(IntegrityError):
        db_session.commit()

    db_session.rollback()


def test_negative_product_stock_is_rejected(db_session):
    tenant = create_test_tenant(
        db_session,
        "electronics-store",
    )

    product = Product(
        tenant_id=tenant.id,
        external_id="negative-stock-product",
        title="Invalid Product",
        price=Decimal("100.00"),
        currency="ETB",
        stock=-5,
    )

    db_session.add(product)

    with pytest.raises(IntegrityError):
        db_session.commit()

    db_session.rollback()


def test_product_cannot_reference_nonexistent_tenant(db_session):
    product = Product(
        tenant_id=uuid4(),
        external_id="orphan-product",
        title="Orphan Product",
        price=Decimal("100.00"),
        currency="ETB",
        stock=5,
    )

    db_session.add(product)

    with pytest.raises(IntegrityError):
        db_session.commit()

    db_session.rollback()


def test_product_defaults_are_applied(db_session):
    tenant = create_test_tenant(
        db_session,
        "electronics-store",
    )

    product = Product(
        tenant_id=tenant.id,
        external_id="default-product",
        title="Default Product",
        price=Decimal("150.00"),
        currency="ETB",
    )

    db_session.add(product)
    db_session.commit()
    db_session.refresh(product)

    assert product.id is not None
    assert product.stock == 0
    assert product.is_active is True
    assert product.created_at is not None
    assert product.updated_at is not None
