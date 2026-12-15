
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.database.base import Base
from bamo.database.models import (
    Customer,
    Order,
    OrderItem,
    Product,
    Tenant,
)
from bamo.orders.service import (
    OrderAlreadyExistsError,
    OrderCustomerNotFoundError,
    OrderNotFoundError,
    OrderProductNotFoundError,
    count_orders,
    create_order,
    get_order,
    list_orders,
)


@pytest.fixture
def db_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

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
        name="Electronics Store",
        slug=f"electronics-{uuid4().hex[:8]}",
    )

    tenant_b = Tenant(
        name="Fashion Store",
        slug=f"fashion-{uuid4().hex[:8]}",
    )

    db_session.add_all([tenant_a, tenant_b])
    db_session.flush()

    return tenant_a, tenant_b


@pytest.fixture
def tenant_products(db_session, two_tenants):
    tenant_a, tenant_b = two_tenants

    products = [
        Product(
            tenant_id=tenant_a.id,
            external_id="PRODUCT-001",
            title="Laptop",
            description="Test laptop",
            category="Electronics",
            price=Decimal("10.00"),
            currency="USD",
            stock=100,
            is_active=True,
        ),
        Product(
            tenant_id=tenant_a.id,
            external_id="PRODUCT-002",
            title="Mouse",
            description="Test mouse",
            category="Electronics",
            price=Decimal("5.00"),
            currency="USD",
            stock=100,
            is_active=True,
        ),
        Product(
            tenant_id=tenant_b.id,
            external_id="PRODUCT-001",
            title="Fashion Product",
            category="Fashion",
            price=Decimal("20.00"),
            currency="USD",
            stock=50,
            is_active=True,
        ),
    ]

    db_session.add_all(products)
    db_session.flush()

    return products


@pytest.fixture
def tenant_customer(db_session, two_tenants):
    tenant_a, tenant_b = two_tenants

    customer_a = Customer(
        tenant_id=tenant_a.id,
        external_id="CUSTOMER-001",
        email="customer-a@example.com",
        display_name="Customer A",
        is_active=True,
    )

    customer_b = Customer(
        tenant_id=tenant_b.id,
        external_id="CUSTOMER-B-001",
        email="customer-b@example.com",
        display_name="Customer B",
        is_active=True,
    )

    db_session.add_all([customer_a, customer_b])
    db_session.flush()

    return customer_a, customer_b


def order_payload(
    external_id="ORDER-001",
    customer_external_id="CUSTOMER-001",
    items=None,
    status="pending",
    ordered_at=None,
):
    if items is None:
        items = [
            {
                "product_external_id": "PRODUCT-001",
                "sku": "LAPTOP-001",
                "quantity": 2,
                "unit_price": Decimal("10.00"),
                "discount_total": Decimal("0.00"),
            },
            {
                "product_external_id": "PRODUCT-002",
                "sku": "MOUSE-001",
                "quantity": 1,
                "unit_price": Decimal("5.00"),
                "discount_total": Decimal("0.00"),
            },
        ]

    subtotal = sum(
        item["unit_price"] * item["quantity"]
        for item in items
    )

    now = datetime.now(timezone.utc)

    return {
        "external_id": external_id,
        "customer_external_id": customer_external_id,
        "status": status,
        "currency": "USD",
        "subtotal": subtotal,
        "discount_total": Decimal("0.00"),
        "tax_total": Decimal("0.00"),
        "shipping_total": Decimal("0.00"),
        "grand_total": subtotal,
        "ordered_at": ordered_at or now,
        "paid_at": now if status in {
            "paid",
            "fulfilled",
            "partially_refunded",
            "refunded",
        } else None,
        "cancelled_at": now if status == "cancelled" else None,
        "items": items,
    }


# --------------------------------------------------
# CREATE ORDER
# --------------------------------------------------


def test_create_order_with_multiple_items(
    db_session,
    two_tenants,
    tenant_products,
    tenant_customer,
):
    tenant_a, _ = two_tenants

    order = create_order(
        db_session,
        tenant_a.id,
        order_payload(),
    )

    assert order.external_id == "ORDER-001"
    assert order.tenant_id == tenant_a.id
    assert order.customer_id == tenant_customer[0].id
    assert order.status == "pending"

    assert len(order.items) == 2

    assert order.subtotal == Decimal("25.00")
    assert order.grand_total == Decimal("25.00")

    first_item = order.items[0]

    assert first_item.external_product_id == "PRODUCT-001"
    assert first_item.product_title == "Laptop"
    assert first_item.quantity == 2
    assert first_item.unit_price == Decimal("10.00")


def test_create_guest_order_without_customer(
    db_session,
    two_tenants,
    tenant_products,
):
    tenant_a, _ = two_tenants

    order = create_order(
        db_session,
        tenant_a.id,
        order_payload(
            external_id="GUEST-ORDER-001",
            customer_external_id=None,
        ),
    )

    assert order.external_id == "GUEST-ORDER-001"
    assert order.customer_id is None
    assert len(order.items) == 2


def test_create_order_preserves_product_snapshots(
    db_session,
    two_tenants,
    tenant_products,
    tenant_customer,
):
    tenant_a, _ = two_tenants

    product = tenant_products[0]
    original_title = product.title

    order = create_order(
        db_session,
        tenant_a.id,
        order_payload(),
    )

    product.title = "Updated Laptop Title"
    db_session.flush()

    saved_order = get_order(
        db_session,
        tenant_a.id,
        order.id,
    )

    assert saved_order.items[0].product_title == original_title
    assert saved_order.items[0].external_product_id == "PRODUCT-001"


def test_create_order_allows_inactive_product(
    db_session,
    two_tenants,
    tenant_products,
    tenant_customer,
):
    tenant_a, _ = two_tenants

    product = tenant_products[0]
    product.is_active = False
    db_session.flush()

    payload = order_payload(
        external_id="INACTIVE-PRODUCT-ORDER",
        items=[
            {
                "product_external_id": "PRODUCT-001",
                "sku": None,
                "quantity": 1,
                "unit_price": Decimal("10.00"),
                "discount_total": Decimal("0.00"),
            }
        ],
    )

    order = create_order(
        db_session,
        tenant_a.id,
        payload,
    )

    assert len(order.items) == 1
    assert order.items[0].product_id == product.id


# --------------------------------------------------
# DUPLICATE PROTECTION
# --------------------------------------------------


def test_create_duplicate_order_raises_error(
    db_session,
    two_tenants,
    tenant_products,
    tenant_customer,
):
    tenant_a, _ = two_tenants

    create_order(
        db_session,
        tenant_a.id,
        order_payload(),
    )

    with pytest.raises(OrderAlreadyExistsError):
        create_order(
            db_session,
            tenant_a.id,
            order_payload(),
        )

    assert count_orders(db_session, tenant_a.id) == 1


def test_same_external_order_id_allowed_for_different_tenants(
    db_session,
    two_tenants,
    tenant_products,
):
    tenant_a, tenant_b = two_tenants

    order_a = create_order(
        db_session,
        tenant_a.id,
        order_payload(
            external_id="SHARED-ORDER-001",
            customer_external_id=None,
        ),
    )

    order_b = create_order(
        db_session,
        tenant_b.id,
        order_payload(
            external_id="SHARED-ORDER-001",
            customer_external_id=None,
            items=[
                {
                    "product_external_id": "PRODUCT-001",
                    "sku": None,
                    "quantity": 1,
                    "unit_price": Decimal("20.00"),
                    "discount_total": Decimal("0.00"),
                }
            ],
        ),
    )

    assert order_a.external_id == order_b.external_id
    assert order_a.tenant_id != order_b.tenant_id


# --------------------------------------------------
# CUSTOMER TENANT ISOLATION
# --------------------------------------------------


def test_order_rejects_customer_from_another_tenant(
    db_session,
    two_tenants,
    tenant_products,
    tenant_customer,
):
    tenant_a, _ = two_tenants
    _, customer_b = tenant_customer

    with pytest.raises(OrderCustomerNotFoundError):
        create_order(
            db_session,
            tenant_a.id,
            order_payload(
                customer_external_id=customer_b.external_id,
            ),
        )

    assert count_orders(db_session, tenant_a.id) == 0


def test_order_rejects_unknown_customer(
    db_session,
    two_tenants,
    tenant_products,
):
    tenant_a, _ = two_tenants

    with pytest.raises(OrderCustomerNotFoundError):
        create_order(
            db_session,
            tenant_a.id,
            order_payload(
                customer_external_id="UNKNOWN-CUSTOMER",
            ),
        )

    assert count_orders(db_session, tenant_a.id) == 0


# --------------------------------------------------
# PRODUCT TENANT ISOLATION
# --------------------------------------------------


def test_order_rejects_product_from_another_tenant(
    db_session,
    two_tenants,
    tenant_products,
):
    tenant_a, _ = two_tenants

    with pytest.raises(OrderProductNotFoundError) as exc_info:
        create_order(
            db_session,
            tenant_a.id,
            order_payload(
                customer_external_id=None,
                items=[
                    {
                        "product_external_id": "PRODUCT-999",
                        "sku": None,
                        "quantity": 1,
                        "unit_price": Decimal("20.00"),
                        "discount_total": Decimal("0.00"),
                    }
                ],
            ),
        )

    assert exc_info.value.external_ids == ["PRODUCT-999"]
    assert count_orders(db_session, tenant_a.id) == 0


def test_order_rejects_mixed_tenant_products(
    db_session,
    two_tenants,
    tenant_products,
):
    tenant_a, _ = two_tenants

    with pytest.raises(OrderProductNotFoundError):
        create_order(
            db_session,
            tenant_a.id,
            order_payload(
                customer_external_id=None,
                items=[
                    {
                        "product_external_id": "PRODUCT-001",
                        "sku": None,
                        "quantity": 1,
                        "unit_price": Decimal("10.00"),
                        "discount_total": Decimal("0.00"),
                    },
                    {
                        "product_external_id": "PRODUCT-999",
                        "sku": None,
                        "quantity": 1,
                        "unit_price": Decimal("20.00"),
                        "discount_total": Decimal("0.00"),
                    },
                ],
            ),
        )

    assert count_orders(db_session, tenant_a.id) == 0


# --------------------------------------------------
# TRANSACTION ROLLBACK
# --------------------------------------------------


def test_order_creation_rolls_back_when_item_creation_fails(
    db_session,
    two_tenants,
    tenant_products,
    monkeypatch,
):
    import bamo.orders.service as order_service

    tenant_a, _ = two_tenants

    original_create_order = order_service.repository_create_order

    def failing_create_order(*args, **kwargs):
        original_create_order(*args, **kwargs)

        raise RuntimeError("Simulated order item creation failure")

    monkeypatch.setattr(
        order_service,
        "repository_create_order",
        failing_create_order,
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated order item creation failure",
    ):
        create_order(
            db_session,
            tenant_a.id,
            order_payload(
                customer_external_id=None,
            ),
        )

    db_session.expire_all()

    saved_orders = db_session.scalars(
        select(Order).where(Order.tenant_id == tenant_a.id)
    ).all()

    saved_items = db_session.scalars(
        select(OrderItem).where(OrderItem.tenant_id == tenant_a.id)
    ).all()

    assert saved_orders == []
    assert saved_items == []


# --------------------------------------------------
# GET ORDER
# --------------------------------------------------


def test_get_order_returns_tenant_order(
    db_session,
    two_tenants,
    tenant_products,
):
    tenant_a, _ = two_tenants

    created = create_order(
        db_session,
        tenant_a.id,
        order_payload(customer_external_id=None),
    )

    retrieved = get_order(
        db_session,
        tenant_a.id,
        created.id,
    )

    assert retrieved.id == created.id
    assert retrieved.external_id == "ORDER-001"
    assert len(retrieved.items) == 2


def test_get_order_rejects_unknown_order(
    db_session,
    two_tenants,
):
    tenant_a, _ = two_tenants

    with pytest.raises(OrderNotFoundError):
        get_order(
            db_session,
            tenant_a.id,
            uuid4(),
        )


def test_tenant_cannot_get_another_tenants_order(
    db_session,
    two_tenants,
    tenant_products,
):
    tenant_a, tenant_b = two_tenants

    order = create_order(
        db_session,
        tenant_b.id,
        order_payload(
            customer_external_id=None,
            items=[
                {
                    "product_external_id": "PRODUCT-001",
                    "sku": None,
                    "quantity": 1,
                    "unit_price": Decimal("20.00"),
                    "discount_total": Decimal("0.00"),
                }
            ],
        ),
    )

    with pytest.raises(OrderNotFoundError):
        get_order(
            db_session,
            tenant_a.id,
            order.id,
        )


# --------------------------------------------------
# LIST ORDERS
# --------------------------------------------------


def test_list_orders_returns_only_tenant_orders(
    db_session,
    two_tenants,
    tenant_products,
):
    tenant_a, tenant_b = two_tenants

    create_order(
        db_session,
        tenant_a.id,
        order_payload(
            external_id="TENANT-A-ORDER",
            customer_external_id=None,
        ),
    )

    create_order(
        db_session,
        tenant_b.id,
        order_payload(
            external_id="TENANT-B-ORDER",
            customer_external_id=None,
            items=[
                {
                    "product_external_id": "PRODUCT-001",
                    "sku": None,
                    "quantity": 1,
                    "unit_price": Decimal("20.00"),
                    "discount_total": Decimal("0.00"),
                }
            ],
        ),
    )

    orders = list_orders(
        db_session,
        tenant_a.id,
    )

    assert len(orders) == 1
    assert orders[0].external_id == "TENANT-A-ORDER"
    assert all(order.tenant_id == tenant_a.id for order in orders)


def test_list_orders_supports_pagination(
    db_session,
    two_tenants,
    tenant_products,
):
    tenant_a, _ = two_tenants

    for index in range(3):
        create_order(
            db_session,
            tenant_a.id,
            order_payload(
                external_id=f"ORDER-{index}",
                customer_external_id=None,
                ordered_at=datetime.now(timezone.utc)
                + timedelta(minutes=index),
            ),
        )

    orders = list_orders(
        db_session,
        tenant_a.id,
        limit=2,
        offset=1,
    )

    assert len(orders) == 2
    assert count_orders(db_session, tenant_a.id) == 3


def test_list_orders_filters_by_status(
    db_session,
    two_tenants,
    tenant_products,
):
    tenant_a, _ = two_tenants

    create_order(
        db_session,
        tenant_a.id,
        order_payload(
            external_id="PENDING-ORDER",
            customer_external_id=None,
            status="pending",
        ),
    )

    create_order(
        db_session,
        tenant_a.id,
        order_payload(
            external_id="PAID-ORDER",
            customer_external_id=None,
            status="paid",
        ),
    )

    paid_orders = list_orders(
        db_session,
        tenant_a.id,
        status="paid",
    )

    assert len(paid_orders) == 1
    assert paid_orders[0].status == "paid"

    assert count_orders(
        db_session,
        tenant_a.id,
        status="paid",
    ) == 1

    assert count_orders(
        db_session,
        tenant_a.id,
        status="pending",
    ) == 1


def test_count_orders_returns_zero_for_empty_tenant(
    db_session,
    two_tenants,
):
    tenant_a, _ = two_tenants

    assert count_orders(db_session, tenant_a.id) == 0
