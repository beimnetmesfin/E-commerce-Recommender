import json
import statistics
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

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


TRENDING_OPTIMIZED_SQL = """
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


FBT_OPTIMIZED_SQL = """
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


def normalize_result(rows):
    return [
        (str(product.id), int(score))
        for product, score in rows
    ]


def capture_plan(session, sql, parameters):
    statement = text(sql).bindparams(**parameters)

    compiled = statement.compile(
        dialect=session.get_bind().dialect,
        compile_kwargs={"render_postcompile": True},
    )

    explain_sql = (
        "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) "
        + compiled.string
    )

    return session.connection().exec_driver_sql(
        explain_sql,
        compiled.params,
    ).scalar_one()


def paired_benchmark(name, current_fn, alternative_fn):
    for _ in range(WARMUP_PAIRS):
        current_fn()
        alternative_fn()

    current_samples = []
    alternative_samples = []
    paired_ratios = []

    for pair_index in range(MEASURED_PAIRS):
        if pair_index % 2 == 0:
            execution_order = (
                ("current", current_fn, current_samples),
                ("alternative", alternative_fn, alternative_samples),
            )
        else:
            execution_order = (
                ("alternative", alternative_fn, alternative_samples),
                ("current", current_fn, current_samples),
            )

        pair_elapsed = {}

        for label, function, samples in execution_order:
            started = time.perf_counter()

            result = function()

            elapsed_ms = (
                time.perf_counter() - started
            ) * 1000

            samples.append(elapsed_ms)
            pair_elapsed[label] = elapsed_ms

            if not result:
                raise RuntimeError(
                    f"{name}/{label} returned no rows."
                )

        paired_ratios.append(
            pair_elapsed["current"]
            / pair_elapsed["alternative"]
        )

    def summarize(samples):
        return {
            "median_ms": round(
                statistics.median(samples),
                3,
            ),
            "min_ms": round(min(samples), 3),
            "max_ms": round(max(samples), 3),
            "samples_ms": [
                round(value, 3)
                for value in samples
            ],
        }

    return {
        "query": name,
        "warmup_pairs": WARMUP_PAIRS,
        "measured_pairs": MEASURED_PAIRS,
        "execution_order": (
            "alternating current-first / alternative-first"
        ),
        "current": summarize(current_samples),
        "alternative": summarize(alternative_samples),
        "median_paired_current_over_alternative": round(
            statistics.median(paired_ratios),
            3,
        ),
        "paired_ratios_current_over_alternative": [
            round(value, 3)
            for value in paired_ratios
        ],
    }


def main():
    url = baseline.build_database_url()

    engine = baseline.create_engine(
        url,
        pool_pre_ping=True,
        hide_parameters=True,
    )

    report = {
        "benchmark": "bamo_analytics_sql_fair_comparison",
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "database": baseline.DATABASE_NAME,
        "database_role": url.username,
        "methodology": {
            "same_result_shape": (
                "ORM Product plus integer score/support"
            ),
            "warmup_pairs": WARMUP_PAIRS,
            "measured_pairs": MEASURED_PAIRS,
            "execution_order": (
                "alternating order per paired sample"
            ),
            "fixture_transaction": "rollback-only",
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
                    "Baseline counts mismatch. "
                    "Refusing benchmark."
                )

            session.rollback()

            fixture_transaction = session.begin()
            benchmark_error = None

            try:
                baseline.verify_identity(session)

                tenant_id, products = baseline.seed_fixture(
                    session,
                    report,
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

                def trending_current():
                    return get_trending_products(
                        session,
                        tenant_id,
                        since,
                        limit=TRENDING_LIMIT,
                    )

                def trending_alternative():
                    statement = (
                        session.query(
                            Product,
                            text("score"),
                        )
                        .from_statement(
                            text(TRENDING_OPTIMIZED_SQL)
                        )
                    )

                    return statement.params(
                        **trending_params
                    ).all()

                def fbt_current():
                    return get_frequently_bought_together(
                        session,
                        tenant_id,
                        target_id,
                        limit=FBT_LIMIT,
                        min_support=FBT_MIN_SUPPORT,
                    )

                def fbt_alternative():
                    statement = (
                        session.query(
                            Product,
                            text("score"),
                        )
                        .from_statement(
                            text(FBT_OPTIMIZED_SQL)
                        )
                    )

                    return statement.params(
                        **fbt_params
                    ).all()

                print(
                    "\n========== VERIFY TRENDING EQUIVALENCE =========="
                )

                current_trending = normalize_result(
                    trending_current()
                )

                alternative_trending = normalize_result(
                    trending_alternative()
                )

                if current_trending != alternative_trending:
                    raise RuntimeError(
                        "Trending alternative differs "
                        "from repository results."
                    )

                report["correctness"][
                    "trending_exact_match"
                ] = True

                print(
                    "Trending exact match: PASS",
                    len(current_trending),
                )

                print(
                    "\n========== VERIFY FBT EQUIVALENCE =========="
                )

                current_fbt = normalize_result(
                    fbt_current()
                )

                alternative_fbt = normalize_result(
                    fbt_alternative()
                )

                if current_fbt != alternative_fbt:
                    raise RuntimeError(
                        "FBT alternative differs "
                        "from repository results."
                    )

                report["correctness"][
                    "fbt_exact_match"
                ] = True

                print(
                    "FBT exact match: PASS",
                    len(current_fbt),
                )

                print(
                    "\n========== FAIR PAIRED TRENDING TIMING =========="
                )

                report["results"]["trending"] = (
                    paired_benchmark(
                        "trending",
                        trending_current,
                        trending_alternative,
                    )
                )

                print(
                    json.dumps(
                        report["results"]["trending"],
                        indent=2,
                    )
                )

                print(
                    "\n========== FAIR PAIRED FBT TIMING =========="
                )

                report["results"]["fbt"] = (
                    paired_benchmark(
                        "frequently_bought_together",
                        fbt_current,
                        fbt_alternative,
                    )
                )

                print(
                    json.dumps(
                        report["results"]["fbt"],
                        indent=2,
                    )
                )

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
                        "trending_alternative",
                        TRENDING_OPTIMIZED_SQL,
                        trending_params,
                    ),
                    (
                        "fbt_alternative",
                        FBT_OPTIMIZED_SQL,
                        fbt_params,
                    ),
                ):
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

        results_dir = (
            ROOT
            / "benchmarks"
            / "results"
        )

        results_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        timestamp = datetime.now(
            timezone.utc
        ).strftime("%Y%m%dT%H%M%SZ")

        report_path = (
            results_dir
            / f"bamo_analytics_sql_fair_comparison_{timestamp}.json"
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
        print(
            "Rollback verified:",
            report["rollback_verified"],
        )
        print(
            "Report:",
            report_path,
        )

    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
