
import os
from datetime import datetime, timezone
from decimal import Decimal
from uuid import uuid4

import pytest

from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from bamo.database.models import Order, OrderItem, Product, Tenant


@pytest.fixture
def postgres_sessions():
    """Create independent sessions against the dedicated test database."""

    database_url = os.getenv("BAMO_TEST_DATABASE_URL")

    if not database_url:
        pytest.skip(
            "Set BAMO_TEST_DATABASE_URL to run PostgreSQL "
            "OrderItem constraint tests."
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
                    "Safety check failed: OrderItem constraint tests "
                    "must run against bamo_test."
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
def test_order_item_records(postgres_sessions):
    """Create two tenants, each with its own product and order."""

    tenant_id = uuid4()
    other_tenant_id = uuid4()

    product_id = uuid4()
    other_product_id = uuid4()

    order_id = uuid4()
    other_order_id = uuid4()

    product_external_id = f"product-{uuid4().hex}"
    other_product_external_id = f"product-{uuid4().hex}"

    product_title = "Order Item Test Product"
    other_product_title = "Other Tenant Test Product"

    with postgres_sessions() as db:
        tenant = Tenant(
            id=tenant_id,
            name="Order Item Constraint Test",
            slug=f"order-item-{tenant_id.hex}",
        )

        other_tenant = Tenant(
            id=other_tenant_id,
            name="Other Order Item Constraint Test",
            slug=f"order-item-{other_tenant_id.hex}",
        )

        db.add_all([tenant, other_tenant])
        db.flush()

        product = Product(
            id=product_id,
            tenant_id=tenant_id,
            external_id=product_external_id,
            title=product_title,
            price=Decimal("100.00"),
            currency="ETB",
            stock=10,
        )

        other_product = Product(
            id=other_product_id,
            tenant_id=other_tenant_id,
            external_id=other_product_external_id,
            title=other_product_title,
            price=Decimal("100.00"),
            currency="ETB",
            stock=10,
        )

        order = Order(
            id=order_id,
            tenant_id=tenant_id,
            external_id=f"order-{uuid4().hex}",
            status="pending",
            currency="ETB",
            subtotal=Decimal("100.00"),
            discount_total=Decimal("0.00"),
            tax_total=Decimal("0.00"),
            shipping_total=Decimal("0.00"),
            grand_total=Decimal("100.00"),
            ordered_at=datetime.now(timezone.utc),
        )

        other_order = Order(
            id=other_order_id,
            tenant_id=other_tenant_id,
            external_id=f"order-{uuid4().hex}",
            status="pending",
            currency="ETB",
            subtotal=Decimal("100.00"),
            discount_total=Decimal("0.00"),
            tax_total=Decimal("0.00"),
            shipping_total=Decimal("0.00"),
            grand_total=Decimal("100.00"),
            ordered_at=datetime.now(timezone.utc),
        )

        db.add_all([
            product,
            other_product,
            order,
            other_order,
        ])
        db.commit()

    yield {
        "tenant_id": tenant_id,
        "other_tenant_id": other_tenant_id,
        "product_id": product_id,
        "other_product_id": other_product_id,
        "product_external_id": product_external_id,
        "other_product_external_id": other_product_external_id,
        "product_title": product_title,
        "other_product_title": other_product_title,
        "order_id": order_id,
        "other_order_id": other_order_id,
    }

    # Delete dependent records before their referenced records.
    with postgres_sessions() as db:
        parameters = {
            "tenant_id": tenant_id,
            "other_tenant_id": other_tenant_id,
        }

        db.execute(
            text(
                "DELETE FROM order_items "
                "WHERE tenant_id IN "
                "(:tenant_id, :other_tenant_id)"
            ),
            parameters,
        )

        db.execute(
            text(
                "DELETE FROM orders "
                "WHERE tenant_id IN "
                "(:tenant_id, :other_tenant_id)"
            ),
            parameters,
        )

        db.execute(
            text(
                "DELETE FROM products "
                "WHERE tenant_id IN "
                "(:tenant_id, :other_tenant_id)"
            ),
            parameters,
        )

        db.execute(
            text(
                "DELETE FROM tenants "
                "WHERE id IN "
                "(:tenant_id, :other_tenant_id)"
            ),
            parameters,
        )

        db.commit()


def make_order_item(
    records,
    quantity=2,
    refunded_quantity=0,
    unit_price=Decimal("50.00"),
    discount_total=Decimal("0.00"),
):
    """Build an OrderItem using the fixture's Tenant A product snapshot."""

    return OrderItem(
        tenant_id=records["tenant_id"],
        order_id=records["order_id"],
        product_id=records["product_id"],
        external_product_id=records["product_external_id"],
        product_title=records["product_title"],
        quantity=quantity,
        refunded_quantity=refunded_quantity,
        unit_price=unit_price,
        discount_total=discount_total,
    )


def assert_constraint_rejected(
    db,
    item,
    expected_constraint,
):
    """Assert PostgreSQL rejects an item using an expected constraint."""

    db.add(item)

    with pytest.raises(IntegrityError) as exc_info:
        db.commit()

    db.rollback()

    actual_constraint = exc_info.value.orig.diag.constraint_name

    if isinstance(expected_constraint, tuple):
        assert actual_constraint in expected_constraint
    else:
        assert actual_constraint == expected_constraint


def test_postgres_accepts_valid_order_item(
    postgres_sessions,
    test_order_item_records,
):
    with postgres_sessions() as db:
        item = make_order_item(
            test_order_item_records,
            quantity=2,
            refunded_quantity=1,
            unit_price=Decimal("50.00"),
            discount_total=Decimal("10.00"),
        )

        db.add(item)
        db.commit()

        assert item.id is not None


def test_postgres_accepts_order_item_defaults(
    postgres_sessions,
    test_order_item_records,
):
    with postgres_sessions() as db:
        item = make_order_item(test_order_item_records)

        db.add(item)
        db.commit()
        db.refresh(item)

        assert item.discount_total == Decimal("0.00")
        assert item.refunded_quantity == 0


def test_postgres_rejects_zero_quantity(
    postgres_sessions,
    test_order_item_records,
):
    with postgres_sessions() as db:
        item = make_order_item(
            test_order_item_records,
            quantity=0,
        )

        assert_constraint_rejected(
            db,
            item,
            "ck_order_items_positive_quantity",
        )


def test_postgres_rejects_negative_refunded_quantity(
    postgres_sessions,
    test_order_item_records,
):
    with postgres_sessions() as db:
        item = make_order_item(
            test_order_item_records,
            refunded_quantity=-1,
        )

        assert_constraint_rejected(
            db,
            item,
            "ck_order_items_valid_refunded_quantity",
        )


def test_postgres_rejects_refunded_quantity_greater_than_quantity(
    postgres_sessions,
    test_order_item_records,
):
    with postgres_sessions() as db:
        item = make_order_item(
            test_order_item_records,
            quantity=2,
            refunded_quantity=3,
        )

        assert_constraint_rejected(
            db,
            item,
            "ck_order_items_valid_refunded_quantity",
        )


def test_postgres_rejects_negative_unit_price(
    postgres_sessions,
    test_order_item_records,
):
    with postgres_sessions() as db:
        item = make_order_item(
            test_order_item_records,
            unit_price=Decimal("-1.00"),
        )

        assert_constraint_rejected(
            db,
            item,
            (
                "ck_order_items_non_negative_unit_price",
                "ck_order_items_discount_not_greater_than_line_total",
            ),
        )


def test_postgres_rejects_negative_discount_total(
    postgres_sessions,
    test_order_item_records,
):
    with postgres_sessions() as db:
        item = make_order_item(
            test_order_item_records,
            discount_total=Decimal("-1.00"),
        )

        assert_constraint_rejected(
            db,
            item,
            "ck_order_items_non_negative_discount_total",
        )


def test_postgres_rejects_discount_greater_than_line_total(
    postgres_sessions,
    test_order_item_records,
):
    with postgres_sessions() as db:
        item = make_order_item(
            test_order_item_records,
            quantity=2,
            unit_price=Decimal("50.00"),
            discount_total=Decimal("101.00"),
        )

        assert_constraint_rejected(
            db,
            item,
            "ck_order_items_discount_not_greater_than_line_total",
        )


def test_postgres_rejects_order_item_using_another_tenants_product(
    postgres_sessions,
    test_order_item_records,
):
    records = test_order_item_records

    with postgres_sessions() as db:
        item = OrderItem(
            tenant_id=records["tenant_id"],
            order_id=records["order_id"],
            product_id=records["other_product_id"],
            external_product_id=records["other_product_external_id"],
            product_title=records["other_product_title"],
            quantity=2,
            unit_price=Decimal("50.00"),
            discount_total=Decimal("0.00"),
        )

        assert_constraint_rejected(
            db,
            item,
            "fk_order_items_tenant_id_products",
        )


def test_postgres_rejects_order_item_using_another_tenants_order(
    postgres_sessions,
    test_order_item_records,
):
    records = test_order_item_records

    with postgres_sessions() as db:
        item = OrderItem(
            tenant_id=records["tenant_id"],
            order_id=records["other_order_id"],
            product_id=records["product_id"],
            external_product_id=records["product_external_id"],
            product_title=records["product_title"],
            quantity=2,
            unit_price=Decimal("50.00"),
            discount_total=Decimal("0.00"),
        )

        assert_constraint_rejected(
            db,
            item,
            "fk_order_items_tenant_id_orders",
        )
