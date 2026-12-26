import json
import statistics
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID

from sqlalchemy import event, text
from sqlalchemy.orm import Session

import benchmark_analytics_queries as baseline
from bamo.database.models import Product
from bamo.recommendation.analytics.repository import (
    get_frequently_bought_together,
    get_trending_products,
)


ROOT = Path(r"C:\yebuna-recommender")

WARMUP_PAIRS = 3
MEASURED_PAIRS = 15

TRENDING_LIMIT = 50
FBT_LIMIT = 50
FBT_MIN_SUPPORT = 2

SCALE_CONFIG = baseline.FixtureConfig(
    product_count=5000,
    event_count=60000,
    order_count=12500,
    target_event_count=6000,
    namespace=UUID(
        "f5b6d0c2-9e41-4d83-a7c5-2b6f1e8a9034"
    ),
    tenant_slug="bamo-analytics-query-scale-5k",
    order_catalog_start=100,
    order_catalog_size=4900,
)


TRENDING_AGGREGATE_SQL = """
WITH event_scores AS (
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
    es.popularity_score AS score
FROM event_scores AS es
JOIN products AS p
    ON p.id = es.product_id
    AND p.tenant_id = es.tenant_id
WHERE
    p.tenant_id = :tenant_id
    AND p.is_active IS TRUE
ORDER BY
    es.popularity_score DESC,
    p.id ASC
LIMIT :limit
"""


TRENDING_MATERIALIZED_SQL = """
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
    es.popularity_score AS score
FROM event_scores AS es
JOIN active_products AS p
    ON p.id = es.product_id
ORDER BY
    es.popularity_score DESC,
    p.id ASC
LIMIT :limit
"""


FBT_AGGREGATE_SQL = """
WITH target_orders AS (
    SELECT DISTINCT
        o.tenant_id,
        o.id AS order_id
    FROM orders AS o
    JOIN order_items AS target_item
        ON target_item.tenant_id = o.tenant_id
        AND target_item.order_id = o.id
    JOIN products AS target_product
        ON target_product.id = target_item.product_id
        AND target_product.tenant_id = target_item.tenant_id
    WHERE
        o.tenant_id = :tenant_id
        AND o.status IN (
            'paid',
            'fulfilled',
            'partially_refunded'
        )
        AND target_item.product_id = :product_id
        AND target_item.quantity > target_item.refunded_quantity
        AND target_product.is_active IS TRUE
),
companion_order_products AS (
    SELECT DISTINCT
        target_orders.tenant_id,
        target_orders.order_id,
        companion_item.product_id
    FROM target_orders
    JOIN order_items AS companion_item
        ON companion_item.tenant_id = target_orders.tenant_id
        AND companion_item.order_id = target_orders.order_id
    WHERE
        companion_item.quantity > companion_item.refunded_quantity
        AND companion_item.product_id <> :product_id
)
SELECT
    p.*,
    COUNT(DISTINCT cop.order_id) AS score
FROM companion_order_products AS cop
JOIN products AS p
    ON p.id = cop.product_id
    AND p.tenant_id = cop.tenant_id
WHERE
    p.tenant_id = :tenant_id
    AND p.is_active IS TRUE
GROUP BY
    p.id
HAVING
    COUNT(DISTINCT cop.order_id) >= :min_support
ORDER BY
    score DESC,
    p.id ASC
LIMIT :limit
"""


FBT_MATERIALIZED_SQL = """
WITH active_products AS MATERIALIZED (
    SELECT p.*
    FROM products AS p
    WHERE
        p.tenant_id = :tenant_id
        AND p.is_active IS TRUE
),
eligible_order_products AS MATERIALIZED (
    SELECT DISTINCT
        o.tenant_id,
        o.id AS order_id,
        oi.product_id
    FROM orders AS o
    JOIN order_items AS oi
        ON oi.tenant_id = o.tenant_id
        AND oi.order_id = o.id
    WHERE
        o.tenant_id = :tenant_id
        AND o.status IN (
            'paid',
            'fulfilled',
            'partially_refunded'
        )
        AND oi.quantity > oi.refunded_quantity
),
target_orders AS MATERIALIZED (
    SELECT DISTINCT
        eop.tenant_id,
        eop.order_id
    FROM eligible_order_products AS eop
    JOIN active_products AS target_product
        ON target_product.id = eop.product_id
    WHERE
        eop.product_id = :product_id
),
companion_order_products AS (
    SELECT DISTINCT
        target_orders.tenant_id,
        target_orders.order_id,
        eop.product_id
    FROM target_orders
    JOIN eligible_order_products AS eop
        ON eop.tenant_id = target_orders.tenant_id
        AND eop.order_id = target_orders.order_id
    WHERE
        eop.product_id <> :product_id
),
support_by_product AS (
    SELECT
        cop.product_id,
        COUNT(DISTINCT cop.order_id) AS score
    FROM companion_order_products AS cop
    GROUP BY cop.product_id
    HAVING
        COUNT(DISTINCT cop.order_id) >= :min_support
)
SELECT
    p.*,
    support.score
FROM support_by_product AS support
JOIN active_products AS p
    ON p.id = support.product_id
ORDER BY
    support.score DESC,
    p.id ASC
LIMIT :limit
"""


FBT_ACTIVE_PRODUCTS_SQL = """
WITH active_products AS MATERIALIZED (
    SELECT *
    FROM products
    WHERE tenant_id = :tenant_id
      AND is_active IS TRUE
),
target_orders AS MATERIALIZED (
    SELECT DISTINCT
        o.tenant_id,
        o.id AS order_id
    FROM orders AS o
    JOIN order_items AS target_item
        ON target_item.tenant_id = o.tenant_id
        AND target_item.order_id = o.id
    WHERE
        o.tenant_id = :tenant_id
        AND o.status IN (
            'paid',
            'fulfilled',
            'partially_refunded'
        )
        AND target_item.product_id = :product_id
        AND target_item.quantity > target_item.refunded_quantity
        AND EXISTS (
            SELECT 1
            FROM active_products AS target_product
            WHERE target_product.id = :product_id
        )
),
companion_support AS (
    SELECT
        companion_item.product_id,
        COUNT(DISTINCT companion_item.order_id) AS score
    FROM target_orders
    JOIN order_items AS companion_item
        ON companion_item.tenant_id = target_orders.tenant_id
        AND companion_item.order_id = target_orders.order_id
    WHERE
        companion_item.quantity > companion_item.refunded_quantity
        AND companion_item.product_id <> :product_id
    GROUP BY companion_item.product_id
    HAVING
        COUNT(DISTINCT companion_item.order_id) >= :min_support
)
SELECT
    p.*,
    support.score
FROM companion_support AS support
JOIN active_products AS p
    ON p.id = support.product_id
ORDER BY
    support.score DESC,
    p.id ASC
LIMIT :limit
"""


FBT_DIRECT_SQL = """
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
        AND o.status IN (
            'paid',
            'fulfilled',
            'partially_refunded'
        )
        AND target_item.product_id = :product_id
        AND target_item.quantity > target_item.refunded_quantity
        AND EXISTS (
            SELECT 1
            FROM products AS target_product
            WHERE
                target_product.tenant_id = :tenant_id
                AND target_product.id = :product_id
                AND target_product.is_active IS TRUE
        )
),
companion_support AS (
    SELECT
        companion_item.product_id,
        COUNT(DISTINCT companion_item.order_id) AS score
    FROM target_orders
    JOIN order_items AS companion_item
        ON companion_item.tenant_id = target_orders.tenant_id
        AND companion_item.order_id = target_orders.order_id
    WHERE
        companion_item.quantity > companion_item.refunded_quantity
        AND companion_item.product_id <> :product_id
    GROUP BY
        companion_item.product_id
    HAVING
        COUNT(DISTINCT companion_item.order_id) >= :min_support
)
SELECT
    p.*,
    support.score
FROM companion_support AS support
JOIN products AS p
    ON p.id = support.product_id
    AND p.tenant_id = :tenant_id
WHERE
    p.is_active IS TRUE
ORDER BY
    support.score DESC,
    p.id ASC
LIMIT :limit
"""


FBT_SUPPORT_FIRST_SQL = """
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
        AND o.status IN (
            'paid',
            'fulfilled',
            'partially_refunded'
        )
        AND target_item.product_id = :product_id
        AND target_item.quantity > target_item.refunded_quantity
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
        companion_item.quantity > companion_item.refunded_quantity
        AND companion_item.product_id <> :product_id
    GROUP BY companion_item.product_id
    HAVING
        COUNT(DISTINCT companion_item.order_id) >= :min_support
)
SELECT
    p.*,
    support.score
FROM companion_support AS support
JOIN products AS p
    ON p.id = support.product_id
    AND p.tenant_id = :tenant_id
WHERE
    p.is_active IS TRUE
ORDER BY
    support.score DESC,
    p.id ASC
LIMIT :limit
"""



FBT_LATERAL_SQL = """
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
        AND o.status IN (
            'paid',
            'fulfilled',
            'partially_refunded'
        )
        AND target_item.product_id = :product_id
        AND target_item.quantity > target_item.refunded_quantity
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
        companion_item.quantity > companion_item.refunded_quantity
        AND companion_item.product_id <> :product_id
    GROUP BY companion_item.product_id
    HAVING
        COUNT(DISTINCT companion_item.order_id) >= :min_support
)
SELECT
    product.*,
    support.score
FROM companion_support AS support
CROSS JOIN LATERAL (
    SELECT p.*
    FROM products AS p
    WHERE
        p.tenant_id = :tenant_id
        AND p.id = support.product_id
        AND p.is_active IS TRUE
    OFFSET 0
) AS product
ORDER BY
    support.score DESC,
    product.id ASC
LIMIT :limit
"""


def normalize_result(rows):
    return [
        (str(product.id), int(score))
        for product, score in rows
    ]


def paired_benchmark(
    name,
    current_fn,
    aggregate_fn,
    materialized_fn,
    direct_fn=None,
    active_products_fn=None,
    support_first_fn=None,
    lateral_fn=None,
):
    functions = {
        "current": current_fn,
        "aggregate": aggregate_fn,
        "materialized": materialized_fn,
    }
    if direct_fn is not None:
        functions["direct"] = direct_fn
    if active_products_fn is not None:
        functions["active_products"] = active_products_fn
    if support_first_fn is not None:
        functions["support_first"] = support_first_fn
    if lateral_fn is not None:
        functions["lateral"] = lateral_fn

    candidates = [
        label for label in functions
        if label != "current"
    ]

    for _ in range(WARMUP_PAIRS):
        for function in functions.values():
            function()

    samples = {
        label: []
        for label in functions
    }

    paired_ratios = {
        candidate: []
        for candidate in candidates
    }

    for pair_index in range(MEASURED_PAIRS):
        labels = list(functions)

        # Rotate starting strategy to reduce order bias.
        rotation = pair_index % len(labels)
        labels = labels[rotation:] + labels[:rotation]

        elapsed = {}

        for label in labels:
            started = time.perf_counter()
            result = functions[label]()
            elapsed_ms = (
                time.perf_counter() - started
            ) * 1000

            samples[label].append(elapsed_ms)
            elapsed[label] = elapsed_ms

            if not result:
                raise RuntimeError(
                    f"{name}/{label} returned no rows."
                )

        for candidate in candidates:
            paired_ratios[candidate].append(
                elapsed["current"] / elapsed[candidate]
            )

    def summarize(values):
        return {
            "median_ms": round(
                statistics.median(values), 3
            ),
            "min_ms": round(min(values), 3),
            "max_ms": round(max(values), 3),
            "samples_ms": [
                round(value, 3)
                for value in values
            ],
        }

    return {
        "query": name,
        "warmup_pairs": WARMUP_PAIRS,
        "measured_pairs": MEASURED_PAIRS,
        "execution_order": (
            "rotating per-query strategy order"
        ),
        **{
            label: summarize(values)
            for label, values in samples.items()
        },
        "median_paired_speedup": {
            candidate: round(
                statistics.median(ratios), 3
            )
            for candidate, ratios in paired_ratios.items()
        },
        "paired_speedup_samples": {
            candidate: [
                round(value, 3)
                for value in ratios
            ]
            for candidate, ratios in paired_ratios.items()
        },
    }


def capture_plan(session, sql, parameters):
    explain_sql = (
        "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) "
        + sql
    )

    # Keep the original DBAPI SQL and parameter structure.
    # Do not rebuild captured ORM SQL with text().bindparams().
    return session.connection().exec_driver_sql(
        explain_sql,
        parameters,
    ).scalar_one()


def capture_named_plan(session, sql, parameters):
    from sqlalchemy import text

    explain_sql = (
        "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) "
        + sql
    )

    return session.execute(
        text(explain_sql),
        parameters,
    ).scalar_one()


def main():
    url = baseline.build_database_url()

    engine = baseline.create_engine(
        url,
        pool_pre_ping=True,
        hide_parameters=True,
    )

    report = {
        "benchmark": "bamo_analytics_sql_three_strategy_scale",
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "database": baseline.DATABASE_NAME,
        "database_role": url.username,
        "workload": {
            "products": SCALE_CONFIG.product_count,
            "events": SCALE_CONFIG.event_count,
            "orders": SCALE_CONFIG.order_count,
            "target_events": SCALE_CONFIG.target_event_count,
            "order_catalog_start": SCALE_CONFIG.order_catalog_start,
            "order_catalog_size": SCALE_CONFIG.order_catalog_size,
            "warmup_pairs": WARMUP_PAIRS,
            "measured_pairs": MEASURED_PAIRS,
        },
        "fixture_config": {
            "tenant_slug": SCALE_CONFIG.tenant_slug,
            "namespace": str(SCALE_CONFIG.namespace),
        },
        "methodology": {
            "same_result_shape": (
                "ORM Product plus integer score/support"
            ),
            "warmup_pairs": WARMUP_PAIRS,
            "measured_pairs": MEASURED_PAIRS,
            "execution_order": (
                "rotating per-query strategy order"
            ),
            "fixture_transaction": "rollback-only",
            "query_plan_capture": (
                "EXPLAIN uses original captured SQL and DBAPI parameters"
            ),
        },
        "correctness": {},
        "results": {},
        "query_plans": {},
        "rollback_verified": False,
    }

    captured = {}

    @event.listens_for(
        engine,
        "before_cursor_execute",
    )
    def capture_repository_sql(
        conn,
        cursor,
        statement,
        parameters,
        context,
        executemany,
    ):
        normalized = statement.lower()

        if (
            "select" in normalized
            and "events" in normalized
            and "products" in normalized
            and "orders" not in normalized
        ):
            captured["trending_current"] = (
                statement,
                parameters,
            )

        if (
            "select" in normalized
            and "orders" in normalized
            and "order_items" in normalized
            and "products" in normalized
        ):
            captured["fbt_current"] = (
                statement,
                parameters,
            )

    try:
        with Session(engine) as session:
            original_counts = baseline.get_counts(session)

            print(
                "========== ORIGINAL DATABASE COUNTS =========="
            )
            print(original_counts)

            if original_counts != baseline.BASELINE_COUNTS:
                raise RuntimeError(
                    "Baseline counts mismatch. Refusing benchmark."
                )

            session.rollback()

            fixture_transaction = session.begin()
            benchmark_error = None

            try:
                baseline.verify_identity(session)

                tenant_id, products = baseline.seed_fixture(
                    session,
                    report,
                    config=SCALE_CONFIG,
                )

                target_id = products[0].id

                since = (
                    datetime.now(timezone.utc)
                    - timedelta(days=7)
                )

                trending_params = {
                    "tenant_id": tenant_id,
                    "since": since,
                    "limit": TRENDING_LIMIT,
                }

                fbt_params = {
                    "tenant_id": tenant_id,
                    "product_id": target_id,
                    "limit": FBT_LIMIT,
                    "min_support": FBT_MIN_SUPPORT,
                }

                def orm_query(sql, params):
                    return (
                        session.query(
                            Product,
                            text("score"),
                        )
                        .from_statement(text(sql))
                        .params(**params)
                        .all()
                    )

                def trending_current():
                    return get_trending_products(
                        session,
                        tenant_id,
                        since,
                        limit=TRENDING_LIMIT,
                    )

                def trending_aggregate():
                    return orm_query(
                        TRENDING_AGGREGATE_SQL,
                        trending_params,
                    )

                def trending_materialized():
                    return orm_query(
                        TRENDING_MATERIALIZED_SQL,
                        trending_params,
                    )

                def fbt_current():
                    return get_frequently_bought_together(
                        session,
                        tenant_id,
                        target_id,
                        limit=FBT_LIMIT,
                        min_support=FBT_MIN_SUPPORT,
                    )

                def fbt_aggregate():
                    return orm_query(
                        FBT_AGGREGATE_SQL,
                        fbt_params,
                    )

                def fbt_materialized():
                    return orm_query(
                        FBT_MATERIALIZED_SQL,
                        fbt_params,
                    )

                def fbt_direct():
                    return orm_query(
                        FBT_DIRECT_SQL,
                        fbt_params,
                    )

                def fbt_active_products():
                    return orm_query(
                        FBT_ACTIVE_PRODUCTS_SQL,
                        fbt_params,
                    )

                def fbt_support_first():
                    return orm_query(
                        FBT_SUPPORT_FIRST_SQL,
                        fbt_params,
                    )

                def fbt_lateral():
                    return orm_query(
                        FBT_LATERAL_SQL,
                        fbt_params,
                    )

                print(
                    "\n========== TRENDING EXACT RESULT CHECK =========="
                )

                current = normalize_result(
                    trending_current()
                )
                aggregate = normalize_result(
                    trending_aggregate()
                )
                materialized = normalize_result(
                    trending_materialized()
                )

                if current != aggregate:
                    raise RuntimeError(
                        "Trending aggregate SQL differs from repository."
                    )

                if current != materialized:
                    raise RuntimeError(
                        "Trending materialized SQL differs from repository."
                    )

                report["correctness"][
                    "trending_aggregate_exact_match"
                ] = True
                report["correctness"][
                    "trending_materialized_exact_match"
                ] = True

                print("Trending aggregate exact match: PASS", len(current))
                print("Trending materialized exact match: PASS", len(current))

                print(
                    "\n========== FBT EXACT RESULT CHECK =========="
                )

                current = normalize_result(
                    fbt_current()
                )
                aggregate = normalize_result(
                    fbt_aggregate()
                )
                materialized = normalize_result(
                    fbt_materialized()
                )
                direct = normalize_result(
                    fbt_direct()
                )
                active_products = normalize_result(
                    fbt_active_products()
                )
                support_first = normalize_result(
                    fbt_support_first()
                )
                lateral = normalize_result(
                    fbt_lateral()
                )

                if current != aggregate:
                    raise RuntimeError(
                        "FBT aggregate SQL differs from repository."
                    )

                if current != materialized:
                    raise RuntimeError(
                        "FBT materialized SQL differs from repository."
                    )

                if current != direct:
                    raise RuntimeError(
                        "FBT direct SQL differs from repository."
                    )

                if current != active_products:
                    raise RuntimeError(
                        "FBT active-products SQL differs from repository."
                    )

                if current != support_first:
                    raise RuntimeError(
                        "FBT support-first SQL differs from repository."
                    )

                if current != lateral:
                    raise RuntimeError(
                        "FBT LATERAL SQL differs from repository."
                    )

                report["correctness"][
                    "fbt_aggregate_exact_match"
                ] = True
                report["correctness"][
                    "fbt_materialized_exact_match"
                ] = True
                report["correctness"][
                    "fbt_direct_exact_match"
                ] = True
                report["correctness"][
                    "fbt_active_products_exact_match"
                ] = True
                report["correctness"][
                    "fbt_support_first_exact_match"
                ] = True
                report["correctness"][
                    "fbt_lateral_exact_match"
                ] = True

                print("FBT aggregate exact match: PASS", len(current))
                print("FBT materialized exact match: PASS", len(current))
                print("FBT direct exact match: PASS", len(current))
                print("FBT active-products exact match: PASS", len(current))
                print("FBT support-first exact match: PASS", len(current))
                print("FBT LATERAL exact match: PASS", len(current))

                print(
                    "\n========== TRENDING THREE-STRATEGY TIMING =========="
                )

                report["results"]["trending"] = paired_benchmark(
                    "trending",
                    trending_current,
                    trending_aggregate,
                    trending_materialized,
                )

                print(json.dumps(
                    report["results"]["trending"],
                    indent=2,
                ))

                print(
                    "\n========== FBT FOUR-STRATEGY TIMING =========="
                )

                report["results"]["fbt"] = paired_benchmark(
                    "frequently_bought_together",
                    fbt_current,
                    fbt_aggregate,
                    fbt_materialized,
                    fbt_direct,
                    fbt_active_products,
                    fbt_support_first,
                    fbt_lateral,
                )

                print(json.dumps(
                    report["results"]["fbt"],
                    indent=2,
                ))

                print(
                    "\n========== CAPTURE QUERY PLANS =========="
                )

                for name, (sql, params) in captured.items():
                    try:
                        with session.begin_nested():
                            report["query_plans"][name] = (
                                capture_plan(
                                    session,
                                    sql,
                                    params,
                                )
                            )
                    except Exception as exc:
                        report["query_plans"][name] = {
                            "error": repr(exc),
                        }

                for name, sql, params in (
                    (
                        "trending_aggregate",
                        TRENDING_AGGREGATE_SQL,
                        trending_params,
                    ),
                    (
                        "trending_materialized",
                        TRENDING_MATERIALIZED_SQL,
                        trending_params,
                    ),
                    (
                        "fbt_aggregate",
                        FBT_AGGREGATE_SQL,
                        fbt_params,
                    ),
                    (
                        "fbt_materialized",
                        FBT_MATERIALIZED_SQL,
                        fbt_params,
                    ),
                    (
                        "fbt_direct",
                        FBT_DIRECT_SQL,
                        fbt_params,
                    ),
                    (
                        "fbt_active_products",
                        FBT_ACTIVE_PRODUCTS_SQL,
                        fbt_params,
                    ),
                    (
                        "fbt_support_first",
                        FBT_SUPPORT_FIRST_SQL,
                        fbt_params,
                    ),
                    (
                        "fbt_lateral",
                        FBT_LATERAL_SQL,
                        fbt_params,
                    ),
                ):
                    try:
                        with session.begin_nested():
                            report["query_plans"][name] = (
                                capture_named_plan(
                                    session,
                                    sql,
                                    params,
                                )
                            )
                    except Exception as exc:
                        report["query_plans"][name] = {
                            "error": repr(exc),
                        }

            except Exception as exc:
                benchmark_error = exc

            finally:
                if fixture_transaction.is_active:
                    fixture_transaction.rollback()

            after_counts = baseline.get_counts(session)

            print(
                "\n========== COUNTS AFTER ROLLBACK =========="
            )
            print(after_counts)

            if after_counts != original_counts:
                raise RuntimeError(
                    "Rollback verification failed."
                )

            report["rollback_verified"] = True

            if benchmark_error is not None:
                report["benchmark_error"] = repr(
                    benchmark_error
                )
                raise benchmark_error

        results_dir = ROOT / "benchmarks" / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now(
            timezone.utc
        ).strftime("%Y%m%dT%H%M%SZ")

        report_path = (
            results_dir
            / f"bamo_analytics_sql_three_strategy_scale_{timestamp}.json"
        )

        report_path.write_text(
            json.dumps(
                report,
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )

        print(
            "\n========== BENCHMARK COMPLETE =========="
        )
        print("Rollback verified:", report["rollback_verified"])
        print("Report:", report_path)

    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
