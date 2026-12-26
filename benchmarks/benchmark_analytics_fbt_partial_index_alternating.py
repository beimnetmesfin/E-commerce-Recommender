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

DATABASE = experiment.DATABASE
ROLE = experiment.ROLE
INDEX_NAME = experiment.INDEX_NAME
INDEX_DDL = experiment.INDEX_DDL
INDEX_DROP = experiment.INDEX_DROP

EXPECTED_COUNTS = experiment.EXPECTED_COUNTS
STRATEGIES = experiment.STRATEGIES

PHASES = (
    {"name": "no_index_1", "indexed": False},
    {"name": "index_1", "indexed": True},
    {"name": "no_index_2", "indexed": False},
    {"name": "index_2", "indexed": True},
)


def verify_phase_state(session, indexed):
    experiment.verify_identity(session)
    experiment.verify_counts(session)

    actual = experiment.index_exists(session)

    if actual != indexed:
        raise RuntimeError(
            f"Unexpected index state: expected {indexed}, got {actual}"
        )


def set_index(engine, indexed):
    with engine.begin() as connection:
        identity = connection.execute(
            text("""
                SELECT current_database(),
                       current_user,
                       current_setting('transaction_read_only')
            """)
        ).one()

        expected = (DATABASE, ROLE, "off")

        if identity != expected:
            raise RuntimeError(
                f"Unsafe index DDL connection identity: {identity}"
            )

        if indexed:
            connection.exec_driver_sql(INDEX_DDL)
        else:
            connection.exec_driver_sql(INDEX_DROP)

        actual = connection.execute(
            text("""
                SELECT EXISTS (
                    SELECT 1
                    FROM pg_indexes
                    WHERE schemaname = 'public'
                      AND indexname = :index_name
                )
            """),
            {"index_name": INDEX_NAME},
        ).scalar_one()

        if actual != indexed:
            raise RuntimeError(
                f"Index DDL verification failed: expected {indexed}, got {actual}"
            )


def main():
    url = baseline.build_database_url().set(
        database=DATABASE
    )

    if url.username != ROLE or url.database != DATABASE:
        raise RuntimeError(
            "Unexpected database URL identity. Refusing benchmark."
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
        "benchmark": "bamo_fbt_partial_index_alternating",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "database": DATABASE,
        "role": ROLE,
        "experimental_index": INDEX_DDL,
        "phase_order": [
            {"name": phase["name"], "indexed": phase["indexed"]}
            for phase in PHASES
        ],
        "workload": {
            "warmups": experiment.WARMUPS,
            "measured_pairs": experiment.PAIRS,
            "strategies": list(STRATEGIES),
        },
        "fixture": {},
        "correctness": {},
        "phases": {},
        "index_cleanup_verified": False,
    }

    index_creation_attempted = False
    expected_results = None

    try:
        with Session(engine) as session:
            verify_phase_state(session, indexed=False)

            tenant_id, target_id = experiment.get_fixture_identity(
                session
            )

            report["fixture"] = {
                "tenant_id": str(tenant_id),
                "target_product_id": str(target_id),
                "tenant_slug": scale.TENANT_SLUG,
                "counts": EXPECTED_COUNTS,
            }

            session.rollback()

        for phase in PHASES:
            phase_name = phase["name"]
            indexed = phase["indexed"]

            print(f"\n========== PHASE: {phase_name} ==========")
            print("Expected index state:", indexed)

            if indexed:
                index_creation_attempted = True
                set_index(engine, indexed=True)
            else:
                set_index(engine, indexed=False)

            with Session(engine) as session:
                verify_phase_state(session, indexed=indexed)

                functions = scale.build_strategies(
                    session,
                    tenant_id,
                    target_id,
                )

                actual_results = experiment.verify_parity(functions)

                if expected_results is None:
                    expected_results = actual_results
                elif actual_results != expected_results:
                    raise RuntimeError(
                        f"Exact result mismatch in phase {phase_name}."
                    )

                report["correctness"][phase_name] = {
                    "result_count": len(actual_results),
                    "exact_parity": True,
                    "matches_first_phase": True,
                }

                phase_results = experiment.measure(functions)

                verify_phase_state(session, indexed=indexed)

                report["phases"][phase_name] = {
                    "indexed": indexed,
                    "results": phase_results,
                }

                print(json.dumps(
                    report["phases"][phase_name],
                    indent=2,
                ))

                session.rollback()

        report["index_cleanup_verified"] = False

    finally:
        try:
            if index_creation_attempted:
                with Session(engine) as session:
                    experiment.verify_identity(session)

                    if experiment.index_exists(session):
                        session.rollback()
                        set_index(engine, indexed=False)

            with Session(engine) as session:
                experiment.verify_identity(session)
                experiment.verify_counts(session)

                if experiment.index_exists(session):
                    raise RuntimeError(
                        "Experimental index remains in lab DB."
                    )

                report["index_cleanup_verified"] = True

        finally:
            engine.dispose()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = (
        RESULTS_DIR
        / f"bamo_fbt_partial_index_alternating_{timestamp}.json"
    )

    report_path.write_text(
        json.dumps(report, indent=2, default=str),
        encoding="utf-8",
    )

    print("\n========== ALTERNATING INDEX EXPERIMENT COMPLETE ==========")
    print("Index removed and verified.")
    print("Report:", report_path)


if __name__ == "__main__":
    main()
