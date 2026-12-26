import json
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

import benchmark_analytics_queries as baseline
import benchmark_analytics_fbt_scale_experiment as scale
import benchmark_analytics_fbt_partial_index_before_after as experiment


ROOT = Path(r"C:\yebuna-recommender")
RESULTS_DIR = ROOT / "benchmarks" / "results"

DATABASE = "bamo_fbt_scale_lab"
ROLE = "bamo_migrator"

EXPECTED_COUNTS = {
    "tenants": 2,
    "products": 5312,
    "events": 312,
    "orders": 10000,
    "order_items": 41089,
}

STRATEGIES = (
    "current",
    "active_products",
    "lateral",
)


def verify_read_only_identity(session):
    identity = session.execute(
        text("""
            SELECT current_database(),
                   current_user,
                   current_setting('transaction_read_only')
        """)
    ).one()

    expected = (DATABASE, ROLE, "on")

    print("DATABASE IDENTITY:", identity)

    if identity != expected:
        raise RuntimeError(
            f"Unexpected read-only database identity: {identity}"
        )


def main():
    url = baseline.build_database_url().set(
        database=DATABASE
    )

    if url.username != ROLE or url.database != DATABASE:
        raise RuntimeError(
            "Unexpected database URL identity. Refusing to run."
        )

    engine = create_engine(
        url,
        pool_pre_ping=True,
        hide_parameters=True,
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%SZ")

    report = {
        "benchmark": "bamo_fbt_no_index_control",
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "database": DATABASE,
        "role": ROLE,
        "database_mutations": False,
        "read_only_transaction": True,
        "experimental_index_expected": False,
        "workload": {
            "warmups": experiment.WARMUPS,
            "measured_pairs": experiment.PAIRS,
            "strategies": list(STRATEGIES),
        },
        "fixture": {},
        "correctness": {},
        "results": {},
    }

    try:
        with Session(engine) as session:
            # Must be the first statement in this transaction.
            session.execute(
                text("SET TRANSACTION READ ONLY")
            )

            verify_read_only_identity(session)
            experiment.verify_counts(session)

            if experiment.index_exists(session):
                raise RuntimeError(
                    "Experimental partial index exists. "
                    "Refusing to run the no-index control."
                )

            tenant_id, target_id = (
                experiment.get_fixture_identity(session)
            )

            report["fixture"] = {
                "tenant_id": str(tenant_id),
                "target_product_id": str(target_id),
                "tenant_slug": scale.TENANT_SLUG,
                "counts": EXPECTED_COUNTS,
            }

            functions = scale.build_strategies(
                session,
                tenant_id,
                target_id,
            )

            expected = experiment.verify_parity(
                functions
            )

            report["correctness"] = {
                "result_count": len(expected),
                "exact_parity": True,
            }

            print("\n========== NO-INDEX CONTROL ==========")
            print("Database:", DATABASE)
            print("Role:", ROLE)
            print("Experimental index absent: PASS")
            print("Read-only transaction: PASS")
            print("Exact result parity: PASS")
            print("Result count:", len(expected))

            report["results"] = experiment.measure(
                functions
            )

            # Verify fixture integrity after all benchmark queries.
            experiment.verify_counts(session)

            if experiment.index_exists(session):
                raise RuntimeError(
                    "Experimental index appeared during the control."
                )

            print("Post-benchmark fixture counts: PASS")
            print("Post-benchmark experimental index absent: PASS")

            print("\n========== CONTROL RESULTS ==========")
            print(
                json.dumps(
                    report["results"],
                    indent=2,
                )
            )

            if experiment.index_exists(session):
                raise RuntimeError(
                    "Experimental index unexpectedly appeared "
                    "during the control benchmark."
                )

        RESULTS_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        report_path = (
            RESULTS_DIR
            / f"bamo_fbt_no_index_control_{timestamp}.json"
        )

        report_path.write_text(
            json.dumps(
                report,
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )

        print("\n========== NO-INDEX CONTROL COMPLETE ==========")
        print("Database unchanged; no DDL or fixture writes.")
        print("Report:", report_path)

    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
