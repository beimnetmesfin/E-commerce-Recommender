import json
import statistics
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import event, text
from sqlalchemy.orm import Session

import benchmark_analytics_queries as baseline
from bamo.recommendation.analytics.repository import (
    get_frequently_bought_together,
    get_trending_products,
)


ROOT = Path(r"C:\yebuna-recommender")

WARMUP_RUNS = 3
MEASURED_RUNS = 15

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
    p.id AS product_id,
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
        o.tenant_id,
        o.id AS order_id,
        companion_item.product_id
    FROM target_orders AS target_orders
    JOIN orders AS o
        ON o.tenant_id = target_orders.tenant_id
        AND o.id = target_orders.order_id
    JOIN order_items AS companion_item
        ON companion_item.tenant_id = o.tenant_id
        AND companion_item.order_id = o.id
    WHERE
        companion_item.quantity > companion_item.refunded_quantity
        AND companion_item.product_id <> :product_id
)
SELECT
    p.id AS product_id,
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


def timed_benchmark(name, function):
    for _ in range(WARMUP_RUNS):
        function()

    samples = []
    result_count = None

    for _ in range(MEASURED_RUNS):
        started = time.perf_counter()
        result = function()
        elapsed_ms = (time.perf_counter() - started) * 1000

        samples.append(elapsed_ms)

        if result_count is None:
            result_count = len(result)

        if len(result) != result_count:
            raise RuntimeError(
                f"{name}: inconsistent result count."
            )

    return {
        "name": name,
        "result_count": result_count,
        "warmup_runs": WARMUP_RUNS,
        "measured_runs": MEASURED_RUNS,
        "median_ms": round(statistics.median(samples), 3),
        "min_ms": round(min(samples), 3),
        "max_ms": round(max(samples), 3),
        "samples_ms": [round(x, 3) for x in samples],
    }


def normalize_repository_result(rows):
    return [
        (str(product.id), int(score))
        for product, score in rows
    ]


def normalize_sql_result(rows):
    return [
        (str(row.product_id), int(row.score))
        for row in rows
    ]


def capture_plan(session, sql, parameters):
    from sqlalchemy import text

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


def main():
    url = baseline.build_database_url()

    from sqlalchemy import create_engine

    engine = create_engine(
        url,
        pool_pre_ping=True,
        hide_parameters=True,
    )

    report = {
        "benchmark": "bamo_analytics_sql_optimization",
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "database": baseline.DATABASE_NAME,
        "database_role": url.username,
        "warmup_runs": WARMUP_RUNS,
        "measured_runs": MEASURED_RUNS,
        "results": {},
        "correctness": {},
        "query_plans": {},
        "rollback_verified": False,
    }

    captured = {}

    @event.listens_for(engine, "before_cursor_execute")
    def capture_baseline_sql(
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
            captured["trending"] = (statement, parameters)

        if (
            "select" in normalized
            and "orders" in normalized
            and "order_items" in normalized
            and "products" in normalized
        ):
            captured["fbt"] = (statement, parameters)

    try:
        with Session(engine) as session:
            original_counts = baseline.get_counts(session)

            print("========== ORIGINAL DATABASE COUNTS ==========")
            print(original_counts)

            if original_counts != baseline.BASELINE_COUNTS:
                raise RuntimeError(
                    "Baseline counts do not match. "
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
                since = datetime.now(timezone.utc) - timedelta(days=7)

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
                    return session.execute(
                        text(TRENDING_OPTIMIZED_SQL),
                        trending_params,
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
                    return session.execute(
                        text(FBT_OPTIMIZED_SQL),
                        fbt_params,
                    ).all()

                print("\n========== CHECK TRENDING EQUIVALENCE ==========")

                current_trending = normalize_repository_result(
                    trending_current()
                )
                alternative_trending = normalize_sql_result(
                    trending_alternative()
                )

                if current_trending != alternative_trending:
                    raise RuntimeError(
                        "Trending SQL alternative does not match "
                        "the repository results exactly."
                    )

                report["correctness"]["trending_exact_match"] = True
                print("Trending exact match: PASS")
                print("Trending rows:", len(current_trending))

                print("\n========== CHECK FBT EQUIVALENCE ==========")

                current_fbt = normalize_repository_result(
                    fbt_current()
                )
                alternative_fbt = normalize_sql_result(
                    fbt_alternative()
                )

                if current_fbt != alternative_fbt:
                    raise RuntimeError(
                        "FBT SQL alternative does not match "
                        "the repository results exactly."
                    )

                report["correctness"]["fbt_exact_match"] = True
                print("FBT exact match: PASS")
                print("FBT rows:", len(current_fbt))

                print("\n========== TRENDING TIMING ==========")

                report["results"]["trending_current"] = timed_benchmark(
                    "trending_current",
                    trending_current,
                )

                report["results"]["trending_alternative"] = timed_benchmark(
                    "trending_alternative",
                    trending_alternative,
                )

                print(report["results"]["trending_current"])
                print(report["results"]["trending_alternative"])

                print("\n========== FBT TIMING ==========")

                report["results"]["fbt_current"] = timed_benchmark(
                    "fbt_current",
                    fbt_current,
                )

                report["results"]["fbt_alternative"] = timed_benchmark(
                    "fbt_alternative",
                    fbt_alternative,
                )

                print(report["results"]["fbt_current"])
                print(report["results"]["fbt_alternative"])

                print("\n========== CAPTURE QUERY PLANS ==========")

                for name, (sql, params) in captured.items():
                    try:
                        with session.begin_nested():
                            report["query_plans"][f"{name}_current"] = (
                                capture_plan(session, sql, params)
                            )
                    except Exception as exc:
                        report["query_plans"][f"{name}_current"] = {
                            "error": repr(exc)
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
                            report["query_plans"][name] = capture_plan(
                                session,
                                sql,
                                params,
                            )
                    except Exception as exc:
                        report["query_plans"][name] = {
                            "error": repr(exc)
                        }

                print(
                    "\nBenchmark fixture transaction "
                    "will be rolled back."
                )

            except Exception as exc:
                benchmark_error = exc

            finally:
                if fixture_transaction.is_active:
                    fixture_transaction.rollback()

            after_counts = baseline.get_counts(session)

            print("\n========== COUNTS AFTER ROLLBACK ==========")
            print(after_counts)

            if after_counts != original_counts:
                raise RuntimeError(
                    "Rollback verification failed."
                )

            report["rollback_verified"] = True

            if benchmark_error is not None:
                report["benchmark_error"] = repr(benchmark_error)
                raise benchmark_error

        results_dir = ROOT / "benchmarks" / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now(
            timezone.utc
        ).strftime("%Y%m%dT%H%M%SZ")

        report_path = (
            results_dir
            / f"bamo_analytics_sql_optimization_{timestamp}.json"
        )

        report_path.write_text(
            json.dumps(report, indent=2, default=str),
            encoding="utf-8",
        )

        print("\n========== BENCHMARK COMPLETE ==========")
        print("Rollback verified:", report["rollback_verified"])
        print("Report:", report_path)

    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
