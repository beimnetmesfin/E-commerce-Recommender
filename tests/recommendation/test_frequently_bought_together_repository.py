
from datetime import datetime, timezone
from decimal import Decimal
from uuid import UUID, uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.database.base import Base
from bamo.database.models import Order, OrderItem, Product, Tenant
from bamo.recommendation.analytics.repository import (
    get_frequently_bought_together,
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


def create_order(
    db_session,
    tenant_id,
    items,
    *,
    status="paid",
    external_id=None,
):
    """
    Create an order and its line items.

    items is a list of:
        (product, quantity, refunded_quantity)
    """
    now = datetime.now(timezone.utc)
    unit_price = Decimal("10.00")

    subtotal = sum(
        unit_price * quantity
        for _, quantity, _ in items
    )

    order = Order(
        tenant_id=tenant_id,
        external_id=external_id or str(uuid4()),
        customer_id=None,
        status=status,
        currency="ETB",
        subtotal=subtotal,
        discount_total=Decimal("0.00"),
        tax_total=Decimal("0.00"),
        shipping_total=Decimal("0.00"),
        grand_total=subtotal,
        ordered_at=now,
        paid_at=now if status != "pending" else None,
        cancelled_at=now if status == "cancelled" else None,
    )

    db_session.add(order)
    db_session.flush()

    order_items = [
        OrderItem(
            tenant_id=tenant_id,
            order_id=order.id,
            product_id=product.id,
            external_product_id=product.external_id,
            product_title=product.title,
            sku=None,
            quantity=quantity,
            unit_price=unit_price,
            discount_total=Decimal("0.00"),
            refunded_quantity=refunded_quantity,
        )
        for product, quantity, refunded_quantity in items
    ]

    db_session.add_all(order_items)
    db_session.flush()

    return order


def test_counts_distinct_orders_not_quantities_or_duplicate_lines(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    target = create_product(db_session, tenant_a.id)
    companion = create_product(db_session, tenant_a.id)

    # The same companion product appears in two separate lines.
    create_order(
        db_session,
        tenant_a.id,
        [
            (target, 2, 0),
            (companion, 1, 0),
            (companion, 3, 0),
        ],
    )

    # A second order contributes one more unit of support.
    create_order(
        db_session,
        tenant_a.id,
        [
            (target, 1, 0),
            (companion, 5, 0),
        ],
    )

    results = get_frequently_bought_together(
        db_session,
        tenant_a.id,
        target.id,
        min_support=2,
    )

    assert [(product.id, support) for product, support in results] == [
        (companion.id, 2),
    ]


def test_excludes_ineligible_order_statuses(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    target = create_product(db_session, tenant_a.id)
    companion = create_product(db_session, tenant_a.id)

    for status in (
        "pending",
        "cancelled",
        "refunded",
    ):
        create_order(
            db_session,
            tenant_a.id,
            [
                (target, 1, 0),
                (companion, 1, 0),
            ],
            status=status,
        )

    create_order(
        db_session,
        tenant_a.id,
        [
            (target, 1, 0),
            (companion, 1, 0),
        ],
        status="paid",
    )

    create_order(
        db_session,
        tenant_a.id,
        [
            (target, 1, 0),
            (companion, 1, 0),
        ],
        status="fulfilled",
    )

    create_order(
        db_session,
        tenant_a.id,
        [
            (target, 1, 0),
            (companion, 1, 0),
        ],
        status="partially_refunded",
    )

    results = get_frequently_bought_together(
        db_session,
        tenant_a.id,
        target.id,
        min_support=1,
    )

    assert [(product.id, support) for product, support in results] == [
        (companion.id, 3),
    ]


def test_excludes_fully_refunded_line_items(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    target = create_product(db_session, tenant_a.id)
    companion = create_product(db_session, tenant_a.id)

    create_order(
        db_session,
        tenant_a.id,
        [
            (target, 2, 0),
            (companion, 1, 1),
        ],
        status="partially_refunded",
    )

    results = get_frequently_bought_together(
        db_session,
        tenant_a.id,
        target.id,
        min_support=1,
    )

    assert results == []


def test_includes_partially_refunded_line_items_with_remaining_quantity(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    target = create_product(db_session, tenant_a.id)
    companion = create_product(db_session, tenant_a.id)

    create_order(
        db_session,
        tenant_a.id,
        [
            (target, 3, 1),
            (companion, 4, 2),
        ],
        status="partially_refunded",
    )

    results = get_frequently_bought_together(
        db_session,
        tenant_a.id,
        target.id,
        min_support=1,
    )

    assert [(product.id, support) for product, support in results] == [
        (companion.id, 1),
    ]


def test_excludes_orders_when_target_line_is_fully_refunded(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    target = create_product(db_session, tenant_a.id)
    companion = create_product(db_session, tenant_a.id)

    create_order(
        db_session,
        tenant_a.id,
        [
            (target, 2, 2),
            (companion, 1, 0),
        ],
        status="partially_refunded",
    )

    results = get_frequently_bought_together(
        db_session,
        tenant_a.id,
        target.id,
        min_support=1,
    )

    assert results == []


def test_isolates_purchase_data_by_tenant(
    db_session,
    tenants,
):
    tenant_a, tenant_b = tenants

    target_a = create_product(db_session, tenant_a.id)
    companion_a = create_product(db_session, tenant_a.id)

    target_b = create_product(db_session, tenant_b.id)
    companion_b = create_product(db_session, tenant_b.id)

    create_order(
        db_session,
        tenant_a.id,
        [
            (target_a, 1, 0),
            (companion_a, 1, 0),
        ],
    )

    create_order(
        db_session,
        tenant_b.id,
        [
            (target_b, 1, 0),
            (companion_b, 1, 0),
        ],
    )

    results = get_frequently_bought_together(
        db_session,
        tenant_a.id,
        target_a.id,
        min_support=1,
    )

    assert [product.id for product, _ in results] == [
        companion_a.id,
    ]


def test_excludes_inactive_companion_products(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    target = create_product(db_session, tenant_a.id)
    active_companion = create_product(db_session, tenant_a.id)
    inactive_companion = create_product(
        db_session,
        tenant_a.id,
        active=False,
    )

    create_order(
        db_session,
        tenant_a.id,
        [
            (target, 1, 0),
            (active_companion, 1, 0),
            (inactive_companion, 1, 0),
        ],
    )

    results = get_frequently_bought_together(
        db_session,
        tenant_a.id,
        target.id,
        min_support=1,
    )

    assert [product.id for product, _ in results] == [
        active_companion.id,
    ]


def test_returns_empty_when_target_product_is_inactive(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    target = create_product(
        db_session,
        tenant_a.id,
        active=False,
    )
    companion = create_product(db_session, tenant_a.id)

    create_order(
        db_session,
        tenant_a.id,
        [
            (target, 1, 0),
            (companion, 1, 0),
        ],
    )

    results = get_frequently_bought_together(
        db_session,
        tenant_a.id,
        target.id,
        min_support=1,
    )

    assert results == []


def test_excludes_target_product_from_its_own_recommendations(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    target = create_product(db_session, tenant_a.id)

    create_order(
        db_session,
        tenant_a.id,
        [(target, 2, 0)],
    )

    results = get_frequently_bought_together(
        db_session,
        tenant_a.id,
        target.id,
        min_support=1,
    )

    assert results == []


def test_respects_minimum_order_support(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    target = create_product(db_session, tenant_a.id)
    companion = create_product(db_session, tenant_a.id)

    create_order(
        db_session,
        tenant_a.id,
        [
            (target, 1, 0),
            (companion, 1, 0),
        ],
    )

    results = get_frequently_bought_together(
        db_session,
        tenant_a.id,
        target.id,
        min_support=2,
    )

    assert results == []


def test_orders_results_by_support_then_product_uuid(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    target = create_product(db_session, tenant_a.id)

    lower_id = UUID("00000000-0000-0000-0000-000000000001")
    higher_id = UUID("00000000-0000-0000-0000-000000000002")

    companion_a = create_product(
        db_session,
        tenant_a.id,
        product_id=lower_id,
    )
    companion_b = create_product(
        db_session,
        tenant_a.id,
        product_id=higher_id,
    )

    # Both companions have support 2.
    for _ in range(2):
        create_order(
            db_session,
            tenant_a.id,
            [
                (target, 1, 0),
                (companion_a, 1, 0),
                (companion_b, 1, 0),
            ],
        )

    # Companion B receives one additional order of support.
    create_order(
        db_session,
        tenant_a.id,
        [
            (target, 1, 0),
            (companion_b, 1, 0),
        ],
    )

    results = get_frequently_bought_together(
        db_session,
        tenant_a.id,
        target.id,
        min_support=1,
    )

    assert [(product.id, support) for product, support in results] == [
        (companion_b.id, 3),
        (companion_a.id, 2),
    ]


def test_uses_product_uuid_as_tiebreaker_for_equal_support(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    target = create_product(db_session, tenant_a.id)

    lower_id = UUID("00000000-0000-0000-0000-000000000001")
    higher_id = UUID("00000000-0000-0000-0000-000000000002")

    companion_a = create_product(
        db_session,
        tenant_a.id,
        product_id=lower_id,
    )
    companion_b = create_product(
        db_session,
        tenant_a.id,
        product_id=higher_id,
    )

    for _ in range(2):
        create_order(
            db_session,
            tenant_a.id,
            [
                (target, 1, 0),
                (companion_a, 1, 0),
                (companion_b, 1, 0),
            ],
        )

    results = get_frequently_bought_together(
        db_session,
        tenant_a.id,
        target.id,
        min_support=1,
    )

    assert [product.id for product, _ in results] == [
        lower_id,
        higher_id,
    ]


def test_respects_result_limit(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    target = create_product(db_session, tenant_a.id)
    companions = [
        create_product(db_session, tenant_a.id)
        for _ in range(3)
    ]

    create_order(
        db_session,
        tenant_a.id,
        [(target, 1, 0)]
        + [(product, 1, 0) for product in companions],
    )

    results = get_frequently_bought_together(
        db_session,
        tenant_a.id,
        target.id,
        limit=2,
        min_support=1,
    )

    assert len(results) == 2


@pytest.mark.parametrize("limit", [0, -1, 101, True, 1.5, "10"])
def test_rejects_invalid_limit(
    db_session,
    tenants,
    limit,
):
    tenant_a, _ = tenants
    target = create_product(db_session, tenant_a.id)

    with pytest.raises(ValueError, match="Limit must be between 1 and 100"):
        get_frequently_bought_together(
            db_session,
            tenant_a.id,
            target.id,
            limit=limit,
        )


@pytest.mark.parametrize(
    "min_support",
    [0, -1, True, 1.5, "2"],
)
def test_rejects_invalid_minimum_support(
    db_session,
    tenants,
    min_support,
):
    tenant_a, _ = tenants
    target = create_product(db_session, tenant_a.id)

    with pytest.raises(
        ValueError,
        match="Minimum support must be a positive integer",
    ):
        get_frequently_bought_together(
            db_session,
            tenant_a.id,
            target.id,
            min_support=min_support,
        )


def test_rejects_invalid_tenant_id(
    db_session,
):
    with pytest.raises(ValueError, match="Invalid tenant ID"):
        get_frequently_bought_together(
            db_session,
            "not-a-uuid",
            uuid4(),
        )


def test_rejects_invalid_product_id(
    db_session,
    tenants,
):
    tenant_a, _ = tenants

    with pytest.raises(ValueError, match="Invalid product ID"):
        get_frequently_bought_together(
            db_session,
            tenant_a.id,
            "not-a-uuid",
        )
