import os
from datetime import datetime, timezone
from decimal import Decimal
from uuid import uuid4

import pytest

from sqlalchemy import create_engine, func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from bamo.database.models import Customer, Order, Tenant


@pytest.fixture
def postgres_sessions():
    """Create independent sessions against the dedicated test database."""

    database_url = os.getenv("BAMO_TEST_DATABASE_URL")

    if not database_url:
        pytest.skip(
            "Set BAMO_TEST_DATABASE_URL to run PostgreSQL "
            "order tenant constraint tests."
        )

    engine = create_engine(database_url, pool_pre_ping=True)

    try:
        with engine.connect() as connection:
            database_name = connection.execute(
                text("SELECT current_database()")
            ).scalar_one()

            if database_name != "bamo_test":
                pytest.fail(
                    "Safety check failed: order tenant constraint "
                    "tests must run against bamo_test."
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
def tenant_records(postgres_sessions):
    """Create two tenants and one customer belonging to each."""

    tenant_a_id = uuid4()
    tenant_b_id = uuid4()

    customer_a_id = uuid4()
    customer_b_id = uuid4()

    with postgres_sessions() as db:
        db.add_all([
            Tenant(
                id=tenant_a_id,
                name="Order Tenant A Test",
                slug=f"order-tenant-a-{tenant_a_id.hex}",
            ),
            Tenant(
                id=tenant_b_id,
                name="Order Tenant B Test",
                slug=f"order-tenant-b-{tenant_b_id.hex}",
            ),
        ])
        db.commit()

        db.add_all([
            Customer(
                id=customer_a_id,
                tenant_id=tenant_a_id,
                external_id=f"customer-a-{uuid4().hex}",
                display_name="Customer A",
            ),
            Customer(
                id=customer_b_id,
                tenant_id=tenant_b_id,
                external_id=f"customer-b-{uuid4().hex}",
                display_name="Customer B",
            ),
        ])
        db.commit()

    yield {
        "tenant_a_id": tenant_a_id,
        "tenant_b_id": tenant_b_id,
        "customer_a_id": customer_a_id,
        "customer_b_id": customer_b_id,
    }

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


def make_order(tenant_id, external_id, customer_id=None):
    """Build a financially valid order."""

    return Order(
        tenant_id=tenant_id,
        external_id=external_id,
        customer_id=customer_id,
        status="pending",
        currency="ETB",
        subtotal=Decimal("100.00"),
        discount_total=Decimal("0.00"),
        tax_total=Decimal("0.00"),
        shipping_total=Decimal("0.00"),
        grand_total=Decimal("100.00"),
        ordered_at=datetime.now(timezone.utc),
    )


def get_order_count(db, tenant_id, external_id):
    """Count orders using a tenant-scoped external ID."""

    return db.scalar(
        select(func.count())
        .select_from(Order)
        .where(
            Order.tenant_id == tenant_id,
            Order.external_id == external_id,
        )
    )


def assert_constraint_rejected(db, record, expected_constraint):
    """Assert PostgreSQL rejects a record for the expected constraint."""

    db.add(record)

    with pytest.raises(IntegrityError) as exc_info:
        db.commit()

    db.rollback()

    actual_constraint = exc_info.value.orig.diag.constraint_name

    assert actual_constraint == expected_constraint


def test_postgres_rejects_order_using_another_tenants_customer(
    postgres_sessions,
    tenant_records,
):
    """An order cannot reference a customer owned by another tenant."""

    records = tenant_records

    with postgres_sessions() as db:
        order = make_order(
            tenant_id=records["tenant_a_id"],
            external_id=f"cross-tenant-{uuid4().hex}",
            customer_id=records["customer_b_id"],
        )

        assert_constraint_rejected(
            db,
            order,
            "fk_orders_tenant_id_customers",
        )


def test_postgres_accepts_order_without_customer(
    postgres_sessions,
    tenant_records,
):
    """A nullable customer_id must allow orders without a customer."""

    records = tenant_records
    external_id = f"no-customer-{uuid4().hex}"

    with postgres_sessions() as db:
        db.add(
            make_order(
                tenant_id=records["tenant_a_id"],
                external_id=external_id,
            )
        )
        db.commit()

        saved_order = db.scalar(
            select(Order).where(
                Order.tenant_id == records["tenant_a_id"],
                Order.external_id == external_id,
            )
        )

        assert saved_order is not None
        assert saved_order.customer_id is None


def test_postgres_accepts_same_external_id_for_different_tenants(
    postgres_sessions,
    tenant_records,
):
    """External order IDs may be reused by different tenants."""

    records = tenant_records
    external_id = f"shared-external-id-{uuid4().hex}"

    with postgres_sessions() as db:
        db.add_all([
            make_order(
                tenant_id=records["tenant_a_id"],
                external_id=external_id,
                customer_id=records["customer_a_id"],
            ),
            make_order(
                tenant_id=records["tenant_b_id"],
                external_id=external_id,
                customer_id=records["customer_b_id"],
            ),
        ])
        db.commit()

        assert get_order_count(
            db, records["tenant_a_id"], external_id
        ) == 1

        assert get_order_count(
            db, records["tenant_b_id"], external_id
        ) == 1


def test_postgres_rejects_duplicate_external_id_within_same_tenant(
    postgres_sessions,
    tenant_records,
):
    """A tenant cannot create two orders with the same external ID."""

    records = tenant_records
    external_id = f"duplicate-{uuid4().hex}"

    with postgres_sessions() as db:
        db.add(
            make_order(
                tenant_id=records["tenant_a_id"],
                external_id=external_id,
                customer_id=records["customer_a_id"],
            )
        )
        db.commit()

        duplicate_order = make_order(
            tenant_id=records["tenant_a_id"],
            external_id=external_id,
            customer_id=records["customer_a_id"],
        )

        assert_constraint_rejected(
            db,
            duplicate_order,
            "uq_orders_tenant_external_id",
        )

        assert get_order_count(
            db, records["tenant_a_id"], external_id
        ) == 1
