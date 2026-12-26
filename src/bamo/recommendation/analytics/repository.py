from datetime import datetime
from uuid import UUID

from sqlalchemy import bindparam, case, func, select, text
from sqlalchemy.orm import Session

from bamo.database.models.event import Event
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

    Qualifying events are aggregated by tenant and product before joining
    active products. Products without qualifying events are omitted.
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

    dialect = db.get_bind().dialect.name

    if dialect == "postgresql":
        query = """
            WITH active_product_ids AS MATERIALIZED (
                SELECT
                    p.id,
                    p.tenant_id
                FROM products AS p
                WHERE
                    p.tenant_id = :tenant_id
                    AND p.is_active IS TRUE
            ),
            event_scores AS MATERIALIZED (
                SELECT
                    e.tenant_id,
                    e.product_id,
                    SUM(
                        CASE e.event_type
                            WHEN 'view' THEN 1
                            WHEN 'click' THEN 2
                            WHEN 'like' THEN 3
                            WHEN 'add_to_cart' THEN 4
                            WHEN 'purchase' THEN 5
                            ELSE 0
                        END
                    ) AS popularity_score
                FROM events AS e
                WHERE
                    e.tenant_id = :tenant_id
                    AND e.occurred_at >= :since
                    AND e.event_type IN (
                        'view',
                        'click',
                        'like',
                        'add_to_cart',
                        'purchase'
                    )
                GROUP BY
                    e.tenant_id,
                    e.product_id
            ),
            top_products AS (
                SELECT
                    active_product_ids.id,
                    active_product_ids.tenant_id,
                    event_scores.popularity_score
                FROM event_scores
                JOIN active_product_ids
                    ON active_product_ids.id = event_scores.product_id
                    AND active_product_ids.tenant_id = event_scores.tenant_id
                ORDER BY
                    event_scores.popularity_score DESC,
                    active_product_ids.id ASC
                LIMIT :limit
            )
            SELECT
                p.*,
                top_products.popularity_score AS score
            FROM top_products
            JOIN products AS p
                ON p.id = top_products.id
                AND p.tenant_id = top_products.tenant_id
            ORDER BY
                top_products.popularity_score DESC,
                p.id ASC
        """
    else:
        query = """
            WITH active_products AS MATERIALIZED (
                SELECT p.*
                FROM products AS p
                WHERE
                    p.tenant_id = :tenant_id
                    AND p.is_active IS TRUE
            ),
            event_scores AS MATERIALIZED (
                SELECT
                    e.tenant_id,
                    e.product_id,
                    SUM(
                        CASE e.event_type
                            WHEN 'view' THEN 1
                            WHEN 'click' THEN 2
                            WHEN 'like' THEN 3
                            WHEN 'add_to_cart' THEN 4
                            WHEN 'purchase' THEN 5
                            ELSE 0
                        END
                    ) AS popularity_score
                FROM events AS e
                WHERE
                    e.tenant_id = :tenant_id
                    AND e.occurred_at >= :since
                    AND e.event_type IN (
                        'view',
                        'click',
                        'like',
                        'add_to_cart',
                        'purchase'
                    )
                GROUP BY
                    e.tenant_id,
                    e.product_id
            )
            SELECT
                p.*,
                event_scores.popularity_score AS score
            FROM event_scores
            JOIN active_products AS p
                ON p.id = event_scores.product_id
            ORDER BY
                event_scores.popularity_score DESC,
                p.id ASC
            LIMIT :limit
        """

    statement = text(query).bindparams(
        bindparam(
            "tenant_id",
            type_=Product.__table__.c.tenant_id.type,
        ),
        bindparam(
            "since",
            type_=Event.__table__.c.occurred_at.type,
        ),
    )

    rows = (
        db.query(Product, text("score"))
        .from_statement(statement)
        .params(
            tenant_id=tenant_id,
            since=since,
            limit=limit,
        )
        .all()
    )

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
    Return active products frequently purchased alongside product_id.

    Support is the number of distinct eligible orders containing both
    products, not the total number of purchased units.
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
        raise ValueError(
            "Minimum support must be a positive integer."
        )

    dialect = db.get_bind().dialect.name

    if dialect == "postgresql":
        product_lookup = """
        CROSS JOIN LATERAL (
            SELECT p.*
            FROM products AS p
            WHERE
                p.tenant_id = :tenant_id
                AND p.id = support.product_id
                AND p.is_active IS TRUE
            OFFSET 0
        ) AS product
        """
    else:
        product_lookup = """
        JOIN products AS product
            ON product.tenant_id = :tenant_id
            AND product.id = support.product_id
            AND product.is_active IS TRUE
        """

    statement = text(f"""
        WITH target_orders AS MATERIALIZED (
            SELECT DISTINCT
                o.tenant_id,
                o.id AS order_id
            FROM orders AS o
            JOIN order_items AS target_item
                ON target_item.tenant_id = o.tenant_id
                AND target_item.order_id = o.id
            WHERE
                o.tenant_id = :tenant_id
                AND o.status IN :eligible_order_statuses
                AND target_item.product_id = :product_id
                AND target_item.quantity >
                    target_item.refunded_quantity
                AND EXISTS (
                    SELECT 1
                    FROM products AS target_product
                    WHERE
                        target_product.tenant_id = :tenant_id
                        AND target_product.id = :product_id
                        AND target_product.is_active IS TRUE
                )
        ),
        companion_support AS MATERIALIZED (
            SELECT
                companion_item.product_id,
                COUNT(DISTINCT companion_item.order_id) AS score
            FROM target_orders
            JOIN order_items AS companion_item
                ON companion_item.tenant_id = target_orders.tenant_id
                AND companion_item.order_id = target_orders.order_id
            WHERE
                companion_item.quantity >
                    companion_item.refunded_quantity
                AND companion_item.product_id <> :product_id
            GROUP BY companion_item.product_id
            HAVING
                COUNT(DISTINCT companion_item.order_id)
                    >= :min_support
        )
        SELECT
            product.*,
            support.score
        FROM companion_support AS support
        {product_lookup}
        ORDER BY
            support.score DESC,
            product.id ASC
        LIMIT :limit
    """).bindparams(
        bindparam(
            "tenant_id",
            type_=Product.__table__.c.tenant_id.type,
        ),
        bindparam(
            "product_id",
            type_=Product.__table__.c.id.type,
        ),
        bindparam(
            "eligible_order_statuses",
            expanding=True,
        ),
    )

    rows = (
        db.query(Product, text("score"))
        .from_statement(statement)
        .params(
            tenant_id=tenant_id,
            product_id=product_id,
            min_support=min_support,
            limit=limit,
            eligible_order_statuses=ELIGIBLE_ORDER_STATUSES,
        )
        .all()
    )

    return [
        (product, int(score))
        for product, score in rows
    ]
