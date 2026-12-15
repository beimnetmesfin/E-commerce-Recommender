import os
from datetime import datetime, timezone
from decimal import Decimal
from uuid import uuid4

import pytest

from sqlalchemy import create_engine, func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from bamo.database.models import Order, Tenant


@pytest.fixture
def postgres_sessions():
    """Create independent sessions against the dedicated test database."""

    database_url = os.getenv("BAMO_TEST_DATABASE_URL")

    if not database_url:
        pytest.skip(
            "Set BAMO_TEST_DATABASE_URL to run PostgreSQL "
            "financial constraint tests."
        )

    engine = create_engine(
        database_url,
        pool_pre_ping=True,
    )

    try:
        with engine.connect() as connection:
            database_name = connection.execute(
                text("SELECT current_database()")
            ).scalar_one()

            if database_name != "bamo_test":
                pytest.fail(
                    "Safety check failed: order financial constraint "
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
def test_tenant_id(postgres_sessions):
    """Create an isolated tenant and remove it after the test."""

    tenant_id = uuid4()

    with postgres_sessions() as db:
        db.add(
            Tenant(
                id=tenant_id,
                name="Order Financial Constraint Test",
                slug=f"order-financial-{tenant_id.hex}",
            )
        )
        db.commit()

    yield tenant_id

    with postgres_sessions() as db:
        db.execute(
            text("DELETE FROM tenants WHERE id = :tenant_id"),
            {"tenant_id": tenant_id},
        )
        db.commit()


def make_order(
    tenant_id,
    external_id,
    subtotal,
    discount,
    tax,
    shipping,
    grand_total,
):
    """Build an order with explicit financial values."""

    return Order(
        tenant_id=tenant_id,
        external_id=external_id,
        status="pending",
        currency="ETB",
        subtotal=Decimal(subtotal),
        discount_total=Decimal(discount),
        tax_total=Decimal(tax),
        shipping_total=Decimal(shipping),
        grand_total=Decimal(grand_total),
        ordered_at=datetime.now(timezone.utc),
    )


def get_order_count(db, external_id):
    """Return the number of persisted orders with this external ID."""

    return db.scalar(
        select(func.count())
        .select_from(Order)
        .where(Order.external_id == external_id)
    )


def test_postgres_accepts_valid_order(
    postgres_sessions,
    test_tenant_id,
):
    """PostgreSQL must accept financially consistent orders."""

    external_id = f"valid-{uuid4().hex}"

    with postgres_sessions() as db:
        db.add(
            make_order(
                tenant_id=test_tenant_id,
                external_id=external_id,
                subtotal="100.00",
                discount="10.00",
                tax="5.00",
                shipping="2.00",
                grand_total="97.00",
            )
        )
        db.commit()

        assert get_order_count(db, external_id) == 1


def test_postgres_accepts_valid_order_with_zero_discount(
    postgres_sessions,
    test_tenant_id,
):
    """PostgreSQL must accept an order with no discount."""

    external_id = f"zero-discount-{uuid4().hex}"

    with postgres_sessions() as db:
        db.add(
            make_order(
                tenant_id=test_tenant_id,
                external_id=external_id,
                subtotal="100.00",
                discount="0.00",
                tax="5.00",
                shipping="2.00",
                grand_total="107.00",
            )
        )
        db.commit()

        assert get_order_count(db, external_id) == 1


def test_postgres_rejects_discount_greater_than_subtotal(
    postgres_sessions,
    test_tenant_id,
):
    """PostgreSQL must enforce discount_total <= subtotal."""

    external_id = f"invalid-discount-{uuid4().hex}"

    with postgres_sessions() as db:
        db.add(
            make_order(
                tenant_id=test_tenant_id,
                external_id=external_id,
                subtotal="100.00",
                discount="110.00",
                tax="20.00",
                shipping="0.00",
                grand_total="10.00",
            )
        )

        with pytest.raises(IntegrityError):
            db.commit()

        db.rollback()

        assert get_order_count(db, external_id) == 0


def test_postgres_rejects_incorrect_grand_total(
    postgres_sessions,
    test_tenant_id,
):
    """PostgreSQL must enforce the order grand-total equation."""

    external_id = f"invalid-total-{uuid4().hex}"

    with postgres_sessions() as db:
        db.add(
            make_order(
                tenant_id=test_tenant_id,
                external_id=external_id,
                subtotal="100.00",
                discount="10.00",
                tax="5.00",
                shipping="2.00",
                grand_total="96.00",
            )
        )

        with pytest.raises(IntegrityError):
            db.commit()

        db.rollback()

        assert get_order_count(db, external_id) == 0
