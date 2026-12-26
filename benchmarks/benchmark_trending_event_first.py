import json
import statistics
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID

from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import Session

import sys

# Make the project root importable when this benchmark is run directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.benchmark_analytics_queries import (
    BASELINE_COUNTS,
    DATABASE_NAME,
    EXPECTED_ROLE,
    FixtureConfig,
    build_database_url,
    get_counts,
    seed_fixture,
    verify_identity,
)
from bamo.recommendation.analytics.repository import (
    get_trending_products,
)


ROOT = Path(r"C:\yebuna-recommender")
WARMUP_RUNS = 3
MEASURED_RUNS = 15
TRENDING_LIMIT = 50

EVENT_FIRST_SQL = text("""
    WITH event_scores AS (
        SELECT
            tenant_id,
            product_id,
            SUM(
                CASE event_type
                    WHEN 'view' THEN 1
                    WHEN 'click' THEN 2
                    WHEN 'like' THEN 3
                    WHEN 'add_to_cart' THEN 4
                    WHEN 'purchase' THEN 5
                    ELSE 0
                END
            ) AS popularity_score
        FROM events
        WHERE tenant_id = :tenant_id
          AND occurred_at >= :since
          AND event_type IN (
              'view',
              'click',
              'like',
              'add_to_cart',
              'purchase'
          )
        GROUP BY tenant_id, product_id
    )
    SELECT
        p.id AS product_id,
        es.popularity_score
    FROM event_scores AS es
    JOIN products AS p
      ON p.tenant_id = es.tenant_id
     AND p.id = es.product_id
    WHERE p.tenant_id = :tenant_id
      AND p.is_active IS TRUE
    ORDER BY es.popularity_score DESC, p.id ASC
    LIMIT :limit
""")


def benchmark_query(name, query_function):
    for _ in range(WARMUP_RUNS):
        query_function()

    samples = []
    last_result = None

    for _ in range(MEASURED_RUNS):
        started = time.perf_counter()
        last_result = query_function()
        elapsed_ms = (time.perf_counter() - started) * 1000
        samples.append(elapsed_ms)

    return {
        "name": name,
        "warmups": WARMUP_RUNS,
        "measured_runs": MEASURED_RUNS,
        "result_count": len(last_result),
        "median_ms": round(statistics.median(samples), 3),
        "min_ms": round(min(samples), 3),
        "max_ms": round(max(samples), 3),
        "samples_ms": [round(value, 3) for value in samples],
    }


def main():
    url = build_database_url()

    if url.database != DATABASE_NAME:
        raise RuntimeError("Unexpected database name.")

    if url.username != EXPECTED_ROLE:
        raise RuntimeError("Unexpected database role.")

    engine = create_engine(
        url,
        pool_pre_ping=True,
        hide_parameters=True,
    )

    original_counts = None
    after_counts = None
    fixture_transaction = None
    benchmark_error = None
    report = {
        "benchmark": "trending_event_first_candidate",
        "database": DATABASE_NAME,
        "role": EXPECTED_ROLE,
        "results": [],
        "parity_verified": False,
        "rollback_verified": False,
    }

    try:
        with Session(engine) as session:
            original_counts = get_counts(session)

            print("========== DATABASE BASELINE ==========")
            print(original_counts)

            if original_counts != BASELINE_COUNTS:
                raise RuntimeError(
                    "Unexpected database baseline. "
                    "Refusing to seed benchmark fixture."
                )

            session.rollback()
            fixture_transaction = session.begin()

            try:
                verify_identity(session)

                fixture_report = {}
                tenant_id, products = seed_fixture(
                    session,
                    fixture_report,
                    FixtureConfig(),
                )

                since = datetime.now(timezone.utc) - timedelta(days=7)

                params = {
                    "tenant_id": tenant_id,
                    "since": since,
                    "limit": TRENDING_LIMIT,
                }

                def current_query():
                    rows = get_trending_products(
                        session,
                        tenant_id,
                        since,
                        limit=TRENDING_LIMIT,
                    )
                    return [
                        (product.id, score)
                        for product, score in rows
                    ]

                def candidate_query():
                    rows = session.execute(
                        EVENT_FIRST_SQL,
                        params,
                    ).all()
                    return [
                        (row.product_id, int(row.popularity_score))
                        for row in rows
                    ]

                captured_query = {}
                capture_enabled = {"value": False}

                def capture_trending_sql(
                    connection,
                    cursor,
                    statement,
                    parameters,
                    context,
                    executemany,
                ):
                    if (
                        capture_enabled["value"]
                        and (
                            statement.lstrip().lower().startswith("select")
                            or statement.lstrip().lower().startswith("with")
                        )
                    ):
                        captured_query["statement"] = statement
                        captured_query["parameters"] = parameters

                event.listen(
                    engine,
                    "before_cursor_execute",
                    capture_trending_sql,
                )

                print("\n========== CURRENT ORM QUERY ==========")
                capture_enabled["value"] = True
                current_result = benchmark_query(
                    "current_orm",
                    current_query,
                )
                capture_enabled["value"] = False
                print(json.dumps(current_result, indent=2))

                print("\n========== EVENT-FIRST SQL CANDIDATE ==========")
                candidate_result = benchmark_query(
                    "event_first_sql",
                    candidate_query,
                )
                print(json.dumps(candidate_result, indent=2))

                current_rows = current_query()
                candidate_rows = candidate_query()

                if current_rows != candidate_rows:
                    print("\n========== PARITY FAILURE ==========")
                    print("Current row count:", len(current_rows))
                    print("Candidate row count:", len(candidate_rows))
                    print("Current first 10:", current_rows[:10])
                    print("Candidate first 10:", candidate_rows[:10])
                    raise RuntimeError(
                        "Candidate does not exactly match current "
                        "ordered product IDs and scores."
                    )

                report["parity_verified"] = True
                report["fixture"] = fixture_report
                report["results"] = [
                    current_result,
                    candidate_result,
                ]

                print("\n========== EXACT PARITY ==========")
                print("Ordered product IDs and scores match.")

                print("\n========== SQLALCHEMY GENERATED SQL ==========")
                if "statement" not in captured_query:
                    raise RuntimeError(
                        "Could not capture SQLAlchemy trending statement."
                    )

                print(captured_query["statement"])
                print("Bound parameter values:", captured_query["parameters"])

                print("\n========== SQLALCHEMY PRODUCTION EXPLAIN ANALYZE ==========")
                production_plan = session.connection().exec_driver_sql(
                    "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) "
                    + captured_query["statement"],
                    captured_query["parameters"],
                ).scalar_one()

                report["production_plan"] = production_plan
                print(json.dumps(production_plan, indent=2, default=str))

                print("\n========== EVENT-FIRST EXPLAIN ANALYZE ==========")
                explain = session.execute(
                    text(
                        "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) "
                        + EVENT_FIRST_SQL.text
                    ),
                    params,
                ).scalar_one()

                report["event_first_plan"] = explain
                print(json.dumps(explain, indent=2, default=str))

            except Exception as exc:
                benchmark_error = exc

            finally:
                if fixture_transaction.is_active:
                    fixture_transaction.rollback()

            after_counts = get_counts(session)

            print("\n========== COUNTS AFTER ROLLBACK ==========")
            print(after_counts)

            if after_counts != original_counts:
                raise RuntimeError(
                    "Rollback verification failed. "
                    f"Before={original_counts}, after={after_counts}"
                )

            report["rollback_verified"] = True

            if benchmark_error is not None:
                raise benchmark_error

        timestamp = datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%SZ"
        )
        report_path = (
            ROOT
            / "benchmarks"
            / "results"
            / f"bamo_trending_event_first_{timestamp}.json"
        )
        report_path.write_text(
            json.dumps(report, indent=2, default=str),
            encoding="utf-8",
        )

        print("\n========== BENCHMARK COMPLETE ==========")
        print("Parity verified:", report["parity_verified"])
        print("Rollback verified:", report["rollback_verified"])
        print("Report:", report_path)

    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
