
from datetime import datetime
from uuid import UUID

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session, aliased

from bamo.database.models.event import Event
from bamo.database.models.order import Order
from bamo.database.models.order_item import OrderItem
from bamo.database.models.product import Product


EVENT_WEIGHTS = {
    "view": 1,
    "click": 2,
    "like": 3,
    "add_to_cart": 4,
    "purchase": 5,
}

ELIGIBLE_ORDER_STATUSES = (
    "paid",
    "fulfilled",
    "partially_refunded",
)


def get_trending_products(
    db: Session,
    tenant_id: UUID,
    since: datetime,
    limit: int = 50,
) -> list[tuple[Product, int]]:
    """
    Return active tenant products ranked by weighted recent interactions.

    The popularity score is calculated from events occurring at or after
    the supplied timestamp. Products without qualifying events are omitted.
    """
    if not isinstance(tenant_id, UUID):
        raise ValueError("Invalid tenant ID.")

    if not isinstance(since, datetime):
        raise ValueError("Since must be a datetime.")

    if since.tzinfo is None or since.utcoffset() is None:
        raise ValueError("Since must be timezone-aware.")

    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or not 1 <= limit <= 100
    ):
        raise ValueError("Limit must be between 1 and 100.")

    weighted_score = func.sum(
        case(
            EVENT_WEIGHTS,
            value=Event.event_type,
            else_=0,
        )
    ).label("popularity_score")

    statement = (
        select(Product, weighted_score)
        .join(
            Event,
            (Event.product_id == Product.id)
            & (Event.tenant_id == Product.tenant_id),
        )
        .where(
            Product.tenant_id == tenant_id,
            Product.is_active.is_(True),
            Event.tenant_id == tenant_id,
            Event.occurred_at >= since,
            Event.event_type.in_(EVENT_WEIGHTS),
        )
        .group_by(Product.id)
        .order_by(
            weighted_score.desc(),
            Product.id.asc(),
        )
        .limit(limit)
    )

    rows = db.execute(statement).all()

    return [
        (product, int(score))
        for product, score in rows
    ]


def get_frequently_bought_together(
    db: Session,
    tenant_id: UUID,
    product_id: UUID,
    limit: int = 50,
    min_support: int = 2,
) -> list[tuple[Product, int]]:
    """
    Return products frequently purchased in the same orders as product_id.

    Support is the number of distinct eligible orders containing both
    products, not the total number of purchased units.

    Eligible order statuses:
        - paid
        - fulfilled
        - partially_refunded

    For partially refunded orders, a line item is included only when its
    remaining purchased quantity is greater than zero.

    Only active products belonging to the requested tenant are returned.
    """
    if not isinstance(tenant_id, UUID):
        raise ValueError("Invalid tenant ID.")

    if not isinstance(product_id, UUID):
        raise ValueError("Invalid product ID.")

    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or not 1 <= limit <= 100
    ):
        raise ValueError("Limit must be between 1 and 100.")

    if (
        isinstance(min_support, bool)
        or not isinstance(min_support, int)
        or min_support < 1
    ):
        raise ValueError("Minimum support must be a positive integer.")

    # One row per tenant/order/product.
    #
    # DISTINCT is important: if an order contains multiple line items
    # for the same product, that order must still count only once.
    eligible_order_products = (
        select(
            Order.tenant_id.label("tenant_id"),
            Order.id.label("order_id"),
            OrderItem.product_id.label("product_id"),
        )
        .join(
            OrderItem,
            (OrderItem.tenant_id == Order.tenant_id)
            & (OrderItem.order_id == Order.id),
        )
        .where(
            Order.tenant_id == tenant_id,
            Order.status.in_(ELIGIBLE_ORDER_STATUSES),
            OrderItem.quantity > OrderItem.refunded_quantity,
        )
        .distinct()
        .subquery("eligible_order_products")
    )

    target_lines = eligible_order_products.alias("target_lines")
    companion_lines = eligible_order_products.alias("companion_lines")

    target_product = aliased(Product)

    order_support = func.count(
        func.distinct(companion_lines.c.order_id)
    ).label("order_support")

    statement = (
        select(Product, order_support)
        .select_from(target_lines)
        .join(
            companion_lines,
            (companion_lines.c.tenant_id == target_lines.c.tenant_id)
            & (companion_lines.c.order_id == target_lines.c.order_id),
        )
        .join(
            target_product,
            (target_product.id == target_lines.c.product_id)
            & (target_product.tenant_id == target_lines.c.tenant_id),
        )
        .join(
            Product,
            (Product.id == companion_lines.c.product_id)
            & (Product.tenant_id == companion_lines.c.tenant_id),
        )
        .where(
            target_lines.c.tenant_id == tenant_id,
            target_lines.c.product_id == product_id,
            target_product.is_active.is_(True),
            Product.tenant_id == tenant_id,
            Product.is_active.is_(True),
            companion_lines.c.product_id != product_id,
        )
        .group_by(Product.id)
        .having(order_support >= min_support)
        .order_by(
            order_support.desc(),
            Product.id.asc(),
        )
        .limit(limit)
    )

    rows = db.execute(statement).all()

    return [
        (product, int(support))
        for product, support in rows
    ]
