import os
from decimal import Decimal
from uuid import uuid4

import pytest

from sqlalchemy import create_engine, func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from bamo.database.models import Customer, Product, Tenant


@pytest.fixture
def postgres_sessions():
    """Create sessions against the dedicated PostgreSQL test database."""

    database_url = os.getenv("BAMO_TEST_DATABASE_URL")

    if not database_url:
        pytest.skip(
            "Set BAMO_TEST_DATABASE_URL to run PostgreSQL "
            "constraint tests."
        )

    engine = create_engine(database_url, pool_pre_ping=True)

    try:
        with engine.connect() as connection:
            database_name = connection.execute(
                text("SELECT current_database()")
            ).scalar_one()

            if database_name != "bamo_test":
                pytest.fail(
                    "Safety check failed: Product and Customer "
                    "constraint tests must run against bamo_test."
                )

        session_factory = sessionmaker(
            bind=engine,
            autoflush=False,
            expire_on_commit=False,
        )

        yield session_factory

    finally:
        engine.dispose()


@pytest.fixture
def two_tenants(postgres_sessions):
    """Create two isolated tenants and clean them up afterward."""

    tenant_a_id = uuid4()
    tenant_b_id = uuid4()

    with postgres_sessions() as db:
        db.add_all(
            [
                Tenant(
                    id=tenant_a_id,
                    name="Product Customer Test A",
                    slug=f"product-customer-a-{tenant_a_id.hex}",
                ),
                Tenant(
                    id=tenant_b_id,
                    name="Product Customer Test B",
                    slug=f"product-customer-b-{tenant_b_id.hex}",
                ),
            ]
        )
        db.commit()

    yield tenant_a_id, tenant_b_id

    with postgres_sessions() as db:
        db.execute(
            text(
                "DELETE FROM tenants "
                "WHERE id IN (:tenant_a_id, :tenant_b_id)"
            ),
            {
                "tenant_a_id": tenant_a_id,
                "tenant_b_id": tenant_b_id,
            },
        )
        db.commit()


def make_product(tenant_id, external_id):
    return Product(
        tenant_id=tenant_id,
        external_id=external_id,
        title="PostgreSQL Constraint Test Product",
        price=Decimal("100.00"),
        currency="ETB",
        stock=10,
    )


def make_customer(tenant_id, external_id):
    return Customer(
        tenant_id=tenant_id,
        external_id=external_id,
        email="constraint-test@example.com",
        display_name="PostgreSQL Constraint Test Customer",
    )


def test_postgres_allows_same_product_external_id_across_tenants(
    postgres_sessions,
    two_tenants,
):
    tenant_a_id, tenant_b_id = two_tenants

    with postgres_sessions() as db:
        db.add_all(
            [
                make_product(tenant_a_id, "SHARED-PRODUCT-001"),
                make_product(tenant_b_id, "SHARED-PRODUCT-001"),
            ]
        )
        db.commit()

        products = db.scalars(
            select(Product).where(
                Product.external_id == "SHARED-PRODUCT-001"
            )
        ).all()

        assert len(products) == 2
        assert {product.tenant_id for product in products} == {
            tenant_a_id,
            tenant_b_id,
        }


def test_postgres_rejects_duplicate_product_external_id_within_tenant(
    postgres_sessions,
    two_tenants,
):
    tenant_a_id, _ = two_tenants

    with postgres_sessions() as db:
        db.add(make_product(tenant_a_id, "DUPLICATE-PRODUCT-001"))
        db.commit()

        db.add(make_product(tenant_a_id, "DUPLICATE-PRODUCT-001"))

        with pytest.raises(IntegrityError):
            db.commit()

        db.rollback()

        stored_count = db.scalar(
            select(func.count())
            .select_from(Product)
            .where(
                Product.tenant_id == tenant_a_id,
                Product.external_id == "DUPLICATE-PRODUCT-001",
            )
        )

        assert stored_count == 1


def test_postgres_rejects_product_with_nonexistent_tenant(
    postgres_sessions,
):
    nonexistent_tenant_id = uuid4()

    with postgres_sessions() as db:
        db.add(make_product(nonexistent_tenant_id, "ORPHAN-PRODUCT-001"))

        with pytest.raises(IntegrityError):
            db.commit()

        db.rollback()

        stored_count = db.scalar(
            select(func.count())
            .select_from(Product)
            .where(Product.tenant_id == nonexistent_tenant_id)
        )

        assert stored_count == 0


def test_postgres_allows_same_customer_external_id_across_tenants(
    postgres_sessions,
    two_tenants,
):
    tenant_a_id, tenant_b_id = two_tenants

    with postgres_sessions() as db:
        db.add_all(
            [
                make_customer(tenant_a_id, "SHARED-CUSTOMER-001"),
                make_customer(tenant_b_id, "SHARED-CUSTOMER-001"),
            ]
        )
        db.commit()

        customers = db.scalars(
            select(Customer).where(
                Customer.external_id == "SHARED-CUSTOMER-001"
            )
        ).all()

        assert len(customers) == 2
        assert {customer.tenant_id for customer in customers} == {
            tenant_a_id,
            tenant_b_id,
        }


def test_postgres_rejects_duplicate_customer_external_id_within_tenant(
    postgres_sessions,
    two_tenants,
):
    tenant_a_id, _ = two_tenants

    with postgres_sessions() as db:
        db.add(make_customer(tenant_a_id, "DUPLICATE-CUSTOMER-001"))
        db.commit()

        db.add(make_customer(tenant_a_id, "DUPLICATE-CUSTOMER-001"))

        with pytest.raises(IntegrityError):
            db.commit()

        db.rollback()

        stored_count = db.scalar(
            select(func.count())
            .select_from(Customer)
            .where(
                Customer.tenant_id == tenant_a_id,
                Customer.external_id == "DUPLICATE-CUSTOMER-001",
            )
        )

        assert stored_count == 1


def test_postgres_rejects_customer_with_nonexistent_tenant(
    postgres_sessions,
):
    nonexistent_tenant_id = uuid4()

    with postgres_sessions() as db:
        db.add(
            make_customer(
                nonexistent_tenant_id,
                "ORPHAN-CUSTOMER-001",
            )
        )

        with pytest.raises(IntegrityError):
            db.commit()

        db.rollback()

        stored_count = db.scalar(
            select(func.count())
            .select_from(Customer)
            .where(Customer.tenant_id == nonexistent_tenant_id)
        )

        assert stored_count == 0


def test_postgres_deleting_tenant_cascades_to_products(
    postgres_sessions,
    two_tenants,
):
    tenant_a_id, _ = two_tenants

    with postgres_sessions() as db:
        db.add(make_product(tenant_a_id, "CASCADE-PRODUCT-001"))
        db.commit()

    with postgres_sessions() as db:
        db.execute(
            text("DELETE FROM tenants WHERE id = :tenant_id"),
            {"tenant_id": tenant_a_id},
        )
        db.commit()

    with postgres_sessions() as db:
        remaining_count = db.scalar(
            select(func.count())
            .select_from(Product)
            .where(Product.tenant_id == tenant_a_id)
        )

        assert remaining_count == 0


def test_postgres_deleting_tenant_cascades_to_customers(
    postgres_sessions,
    two_tenants,
):
    tenant_a_id, _ = two_tenants

    with postgres_sessions() as db:
        db.add(make_customer(tenant_a_id, "CASCADE-CUSTOMER-001"))
        db.commit()

    with postgres_sessions() as db:
        db.execute(
            text("DELETE FROM tenants WHERE id = :tenant_id"),
            {"tenant_id": tenant_a_id},
        )
        db.commit()

    with postgres_sessions() as db:
        remaining_count = db.scalar(
            select(func.count())
            .select_from(Customer)
            .where(Customer.tenant_id == tenant_a_id)
        )

        assert remaining_count == 0
