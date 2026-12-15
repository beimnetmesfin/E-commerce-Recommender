import os
from decimal import Decimal
from uuid import uuid4

import pytest

from sqlalchemy import create_engine, func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from bamo.database.models import Customer, Event, Product, Tenant


@pytest.fixture
def postgres_sessions():
    """Create independent sessions against the dedicated test database."""

    database_url = os.getenv("BAMO_TEST_DATABASE_URL")

    if not database_url:
        pytest.skip(
            "Set BAMO_TEST_DATABASE_URL to run PostgreSQL "
            "event tenant constraint tests."
        )

    engine = create_engine(database_url, pool_pre_ping=True)

    try:
        with engine.connect() as connection:
            database_name = connection.execute(
                text("SELECT current_database()")
            ).scalar_one()

            if database_name != "bamo_test":
                pytest.fail(
                    "Safety check failed: event tenant constraint "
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
def event_records(postgres_sessions):
    """Create two tenants with their own products and customers."""

    tenant_a_id = uuid4()
    tenant_b_id = uuid4()

    product_a_id = uuid4()
    product_b_id = uuid4()

    customer_a_id = uuid4()
    customer_b_id = uuid4()

    with postgres_sessions() as db:
        db.add_all([
            Tenant(
                id=tenant_a_id,
                name="Event Tenant A Test",
                slug=f"event-tenant-a-{tenant_a_id.hex}",
            ),
            Tenant(
                id=tenant_b_id,
                name="Event Tenant B Test",
                slug=f"event-tenant-b-{tenant_b_id.hex}",
            ),
        ])
        db.commit()

        db.add_all([
            Product(
                id=product_a_id,
                tenant_id=tenant_a_id,
                external_id=f"product-a-{uuid4().hex}",
                title="Tenant A Product",
                price=Decimal("100.00"),
                currency="ETB",
                stock=10,
            ),
            Product(
                id=product_b_id,
                tenant_id=tenant_b_id,
                external_id=f"product-b-{uuid4().hex}",
                title="Tenant B Product",
                price=Decimal("100.00"),
                currency="ETB",
                stock=10,
            ),
            Customer(
                id=customer_a_id,
                tenant_id=tenant_a_id,
                external_id=f"customer-a-{uuid4().hex}",
                display_name="Tenant A Customer",
            ),
            Customer(
                id=customer_b_id,
                tenant_id=tenant_b_id,
                external_id=f"customer-b-{uuid4().hex}",
                display_name="Tenant B Customer",
            ),
        ])
        db.commit()

    yield {
        "tenant_a_id": tenant_a_id,
        "tenant_b_id": tenant_b_id,
        "product_a_id": product_a_id,
        "product_b_id": product_b_id,
        "customer_a_id": customer_a_id,
        "customer_b_id": customer_b_id,
    }

    with postgres_sessions() as db:
        db.execute(
            text(
                "DELETE FROM events "
                "WHERE tenant_id IN (:tenant_a_id, :tenant_b_id)"
            ),
            {
                "tenant_a_id": tenant_a_id,
                "tenant_b_id": tenant_b_id,
            },
        )

        db.execute(
            text(
                "DELETE FROM products "
                "WHERE tenant_id IN (:tenant_a_id, :tenant_b_id)"
            ),
            {
                "tenant_a_id": tenant_a_id,
                "tenant_b_id": tenant_b_id,
            },
        )

        db.execute(
            text(
                "DELETE FROM customers "
                "WHERE tenant_id IN (:tenant_a_id, :tenant_b_id)"
            ),
            {
                "tenant_a_id": tenant_a_id,
                "tenant_b_id": tenant_b_id,
            },
        )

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


def make_event(tenant_id, product_id, customer_id=None, event_type="view"):
    """Build an event with explicit tenant ownership."""

    return Event(
        tenant_id=tenant_id,
        product_id=product_id,
        customer_id=customer_id,
        event_type=event_type,
        session_id=f"test-session-{uuid4().hex}",
        event_metadata={},
    )


def assert_constraint_rejected(db, record, expected_constraint):
    """Assert PostgreSQL rejects a record for the expected constraint."""

    db.add(record)

    with pytest.raises(IntegrityError) as exc_info:
        db.commit()

    db.rollback()

    actual_constraint = exc_info.value.orig.diag.constraint_name

    assert actual_constraint == expected_constraint


def get_event_count(db, tenant_id):
    """Count events belonging to a tenant."""

    return db.scalar(
        select(func.count())
        .select_from(Event)
        .where(Event.tenant_id == tenant_id)
    )


def test_postgres_accepts_valid_same_tenant_event(
    postgres_sessions,
    event_records,
):
    """PostgreSQL accepts an event with same-tenant references."""

    records = event_records

    with postgres_sessions() as db:
        event_record = make_event(
            tenant_id=records["tenant_a_id"],
            product_id=records["product_a_id"],
            customer_id=records["customer_a_id"],
        )

        db.add(event_record)
        db.commit()

        assert event_record.id is not None
        assert get_event_count(db, records["tenant_a_id"]) == 1


def test_postgres_rejects_event_using_another_tenants_product(
    postgres_sessions,
    event_records,
):
    """An event cannot reference a product owned by another tenant."""

    records = event_records

    with postgres_sessions() as db:
        event_record = make_event(
            tenant_id=records["tenant_a_id"],
            product_id=records["product_b_id"],
        )

        assert_constraint_rejected(
            db,
            event_record,
            "fk_events_tenant_product",
        )

        assert get_event_count(db, records["tenant_a_id"]) == 0


def test_postgres_rejects_event_using_another_tenants_customer(
    postgres_sessions,
    event_records,
):
    """An event cannot reference a customer owned by another tenant."""

    records = event_records

    with postgres_sessions() as db:
        event_record = make_event(
            tenant_id=records["tenant_a_id"],
            product_id=records["product_a_id"],
            customer_id=records["customer_b_id"],
        )

        assert_constraint_rejected(
            db,
            event_record,
            "fk_events_tenant_customer",
        )

        assert get_event_count(db, records["tenant_a_id"]) == 0


def test_postgres_accepts_event_without_customer(
    postgres_sessions,
    event_records,
):
    """A nullable customer_id allows anonymous product events."""

    records = event_records

    with postgres_sessions() as db:
        event_record = make_event(
            tenant_id=records["tenant_a_id"],
            product_id=records["product_a_id"],
        )

        db.add(event_record)
        db.commit()

        saved_event = db.scalar(
            select(Event).where(
                Event.id == event_record.id,
                Event.tenant_id == records["tenant_a_id"],
            )
        )

        assert saved_event is not None
        assert saved_event.customer_id is None


def test_postgres_rejects_unsupported_event_type(
    postgres_sessions,
    event_records,
):
    """PostgreSQL enforces the supported event-type check constraint."""

    records = event_records

    with postgres_sessions() as db:
        event_record = make_event(
            tenant_id=records["tenant_a_id"],
            product_id=records["product_a_id"],
            event_type="invalid_event",
        )

        assert_constraint_rejected(
            db,
            event_record,
            "ck_events_valid_event_type",
        )
