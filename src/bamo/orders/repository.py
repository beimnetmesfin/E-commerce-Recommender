
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from bamo.database.models.customer import Customer
from bamo.database.models.order import Order
from bamo.database.models.order_item import OrderItem
from bamo.database.models.product import Product


def get_customer_by_external_id(
    db: Session,
    tenant_id: UUID,
    external_id: str,
) -> Customer | None:
    """Find a customer using an external ID within one tenant."""

    statement = select(Customer).where(
        Customer.tenant_id == tenant_id,
        Customer.external_id == external_id,
    )

    return db.scalar(statement)


def get_products_by_external_ids(
    db: Session,
    tenant_id: UUID,
    external_ids: set[str],
) -> dict[str, Product]:
    """Resolve product external IDs within one tenant."""

    if not external_ids:
        return {}

    statement = select(Product).where(
        Product.tenant_id == tenant_id,
        Product.external_id.in_(external_ids),
    )

    products = db.scalars(statement).all()

    return {
        product.external_id: product
        for product in products
    }


def get_order_by_external_id(
    db: Session,
    tenant_id: UUID,
    external_id: str,
) -> Order | None:
    """Find an order using its tenant-scoped external ID."""

    statement = (
        select(Order)
        .options(selectinload(Order.items))
        .where(
            Order.tenant_id == tenant_id,
            Order.external_id == external_id,
        )
    )

    return db.scalar(statement)


def get_order_by_id(
    db: Session,
    tenant_id: UUID,
    order_id: UUID,
) -> Order | None:
    """Retrieve a tenant-owned order with its items."""

    statement = (
        select(Order)
        .options(selectinload(Order.items))
        .where(
            Order.tenant_id == tenant_id,
            Order.id == order_id,
        )
    )

    return db.scalar(statement)


def create_order(
    db: Session,
    tenant_id: UUID,
    order_data: dict,
    customer_id: UUID | None,
    resolved_products: dict[str, Product],
) -> Order:
    """Create an order and its historical line-item snapshots."""

    order = Order(
        tenant_id=tenant_id,
        external_id=order_data["external_id"],
        customer_id=customer_id,
        status=order_data["status"],
        currency=order_data["currency"],
        subtotal=order_data["subtotal"],
        discount_total=order_data["discount_total"],
        tax_total=order_data["tax_total"],
        shipping_total=order_data["shipping_total"],
        grand_total=order_data["grand_total"],
        ordered_at=order_data["ordered_at"],
        paid_at=order_data["paid_at"],
        cancelled_at=order_data["cancelled_at"],
    )

    db.add(order)
    db.flush()

    order_items = []

    for item_data in order_data["items"]:
        product = resolved_products[
            item_data["product_external_id"]
        ]

        order_item = OrderItem(
            tenant_id=tenant_id,
            order_id=order.id,
            product_id=product.id,
            external_product_id=product.external_id,
            product_title=product.title,
            sku=item_data["sku"],
            quantity=item_data["quantity"],
            unit_price=item_data["unit_price"],
            discount_total=item_data["discount_total"],
            refunded_quantity=0,
        )

        order_items.append(order_item)

    db.add_all(order_items)
    db.flush()

    return order


def list_orders(
    db: Session,
    tenant_id: UUID,
    limit: int = 50,
    offset: int = 0,
    status: str | None = None,
) -> list[Order]:
    """Return orders belonging to one tenant."""

    statement = select(Order).where(
        Order.tenant_id == tenant_id,
    )

    if status is not None:
        statement = statement.where(
            Order.status == status,
        )

    statement = (
        statement
        .options(selectinload(Order.items))
        .order_by(
            Order.ordered_at.desc(),
            Order.id.desc(),
        )
        .limit(limit)
        .offset(offset)
    )

    return list(db.scalars(statement).all())


def count_orders(
    db: Session,
    tenant_id: UUID,
    status: str | None = None,
) -> int:
    """Count orders belonging to one tenant."""

    statement = (
        select(func.count())
        .select_from(Order)
        .where(Order.tenant_id == tenant_id)
    )

    if status is not None:
        statement = statement.where(
            Order.status == status,
        )

    return db.scalar(statement) or 0
