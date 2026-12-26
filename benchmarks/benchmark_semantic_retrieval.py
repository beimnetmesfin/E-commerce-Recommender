import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from time import perf_counter

from dotenv import dotenv_values
from sqlalchemy import create_engine, event, func, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

from bamo.database.models import Product, Tenant
from bamo.ml.embeddings.service import EmbeddingService
from bamo.ml.vector_store.index_manager import IndexManager
from bamo.recommendation.candidate_generation.sources.semantic import (
    SemanticCandidateSource,
)


ROOT = Path(r"C:\yebuna-recommender")
DATABASE_NAME = "bamo_perf_test"
TENANT_SLUG = "bamo-profile-performance-benchmark"

STORAGE_DIR = ROOT / "benchmarks" / "tenant_index_storage"
RESULTS_DIR = ROOT / "benchmarks" / "results"

DIMENSION = 384
QUERY = "recommended products for everyday use"
LIMIT = 10
WARMUPS = 2
REPEATS = 7


def ms(seconds):
    return round(seconds * 1000, 3)


def summary(values):
    return {
        "samples_ms": [ms(value) for value in values],
        "median_ms": ms(median(values)),
        "minimum_ms": ms(min(values)),
        "maximum_ms": ms(max(values)),
    }


if not STORAGE_DIR.is_dir():
    raise RuntimeError("Isolated benchmark index storage is missing.")

env = dotenv_values(ROOT / ".env")
raw_url = env.get("BAMO_MIGRATION_DATABASE_URL")

if not raw_url:
    raise RuntimeError("BAMO_MIGRATION_DATABASE_URL is missing.")

url = make_url(raw_url).set(
    drivername="postgresql+psycopg",
    database=DATABASE_NAME,
)

if url.username != "bamo_migrator":
    raise RuntimeError("Unexpected database role.")

if url.host not in ("localhost", "127.0.0.1"):
    raise RuntimeError("Unexpected database host.")

engine = create_engine(url, pool_pre_ping=True)

# Every connection used by this benchmark defaults to read-only.
@event.listens_for(engine, "connect")
def set_connection_read_only(dbapi_connection, connection_record):
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("SET default_transaction_read_only = on")
    finally:
        cursor.close()


sql_seconds = 0.0
sql_statements = 0


@event.listens_for(engine, "before_cursor_execute")
def before_cursor_execute(
    connection,
    cursor,
    statement,
    parameters,
    context,
    executemany,
):
    context._benchmark_started = perf_counter()


@event.listens_for(engine, "after_cursor_execute")
def after_cursor_execute(
    connection,
    cursor,
    statement,
    parameters,
    context,
    executemany,
):
    global sql_seconds, sql_statements

    started = getattr(context, "_benchmark_started", None)

    if started is not None:
        sql_seconds += perf_counter() - started
        sql_statements += 1


SessionFactory = sessionmaker(
    bind=engine,
    expire_on_commit=False,
)

report = {
    "benchmark": "semantic_candidate_retrieval",
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "database": DATABASE_NAME,
    "database_role": url.username,
    "tenant_slug": TENANT_SLUG,
    "query": QUERY,
    "limit": LIMIT,
    "warmups": WARMUPS,
    "repeats": REPEATS,
    "storage_directory": str(STORAGE_DIR),
}

try:
    print("\n========== MODEL INITIALIZATION ==========")

    model_start = perf_counter()
    embedding_service = EmbeddingService(
        expected_dimension=DIMENSION
    )
    model_init_ms = ms(perf_counter() - model_start)

    print("Model:", embedding_service.model_name)
    print("Dimension:", embedding_service.dimension)
    print("Initialization:", model_init_ms, "ms")

    index_manager = IndexManager(
        dimension=DIMENSION,
        storage_dir=STORAGE_DIR,
    )

    source = SemanticCandidateSource(
        embedding_service=embedding_service,
        index_manager=index_manager,
        session_factory=SessionFactory,
    )

    embedding_times = []
    refresh_times = []

    original_encode = embedding_service.encode

    def timed_encode(texts, batch_size=32):
        started = perf_counter()
        try:
            return original_encode(texts, batch_size=batch_size)
        finally:
            embedding_times.append(perf_counter() - started)

    embedding_service.encode = timed_encode

    original_refresh = index_manager.refresh_tenant

    def timed_refresh(tenant_id):
        started = perf_counter()
        try:
            return original_refresh(tenant_id)
        finally:
            refresh_times.append(perf_counter() - started)

    index_manager.refresh_tenant = timed_refresh

    print("\n========== DATABASE SAFETY CHECK ==========")

    with Session(engine) as session:
        with session.begin():
            session.execute(text("SET TRANSACTION READ ONLY"))

            identity = session.execute(text("""
                SELECT
                    current_database(),
                    current_user,
                    current_setting('transaction_read_only')
            """)).one()

            if identity != (
                DATABASE_NAME,
                "bamo_migrator",
                "on",
            ):
                raise RuntimeError(
                    f"Database safety check failed: {identity}"
                )

            tenant = session.scalar(
                select(Tenant).where(Tenant.slug == TENANT_SLUG)
            )

            if tenant is None:
                raise RuntimeError("Benchmark tenant not found.")

            active_count = session.scalar(
                select(func.count())
                .select_from(Product)
                .where(
                    Product.tenant_id == tenant.id,
                    Product.is_active.is_(True),
                )
            )

            if active_count != 312:
                raise RuntimeError(
                    f"Expected 312 active products, found {active_count}."
                )

            print("Database:", identity[0])
            print("Role:", identity[1])
            print("Read only:", identity[2])
            print("Tenant:", tenant.id)
            print("Active products:", active_count)

            print("\n========== COLD RETRIEVAL ==========")

            sql_before = sql_seconds
            statements_before = sql_statements
            embedding_before = len(embedding_times)
            refresh_before = len(refresh_times)

            cold_start = perf_counter()

            cold_results = source.retrieve_candidates(
                db=session,
                tenant_id=tenant.id,
                query=QUERY,
                limit=LIMIT,
            )

            cold_total = perf_counter() - cold_start

            if len(cold_results) != LIMIT:
                raise RuntimeError(
                    f"Expected {LIMIT} cold candidates, "
                    f"received {len(cold_results)}."
                )

            if not index_manager.is_tenant_loaded(tenant.id):
                raise RuntimeError("Cold retrieval did not load the index.")

            cold_embedding = sum(embedding_times[embedding_before:])
            cold_refresh = sum(refresh_times[refresh_before:])
            cold_sql = sql_seconds - sql_before
            cold_statement_count = sql_statements - statements_before

            print("Candidates:", len(cold_results))
            print("Total:", ms(cold_total), "ms")
            print("Query embedding:", ms(cold_embedding), "ms")
            print("Snapshot refresh/load:", ms(cold_refresh), "ms")
            print("SQL cursor execution:", ms(cold_sql), "ms")
            print("SQL statements:", cold_statement_count)

            print("\n========== WARMUP ==========")

            for index in range(WARMUPS):
                results = source.retrieve_candidates(
                    db=session,
                    tenant_id=tenant.id,
                    query=QUERY,
                    limit=LIMIT,
                )

                if len(results) != LIMIT:
                    raise RuntimeError(
                        f"Warmup {index + 1} returned "
                        f"{len(results)} candidates."
                    )

                print(f"Warmup {index + 1}: PASS")

            print("\n========== WARM MEASUREMENTS ==========")

            total_times = []
            measured_embedding_times = []
            measured_refresh_times = []
            measured_sql_times = []
            measured_sql_counts = []

            for index in range(REPEATS):
                sql_before = sql_seconds
                statements_before = sql_statements
                embedding_before = len(embedding_times)
                refresh_before = len(refresh_times)

                started = perf_counter()

                results = source.retrieve_candidates(
                    db=session,
                    tenant_id=tenant.id,
                    query=QUERY,
                    limit=LIMIT,
                )

                elapsed = perf_counter() - started

                if len(results) != LIMIT:
                    raise RuntimeError(
                        f"Run {index + 1} returned "
                        f"{len(results)} candidates."
                    )

                if len(embedding_times) != embedding_before + 1:
                    raise RuntimeError(
                        "Unexpected query embedding call count."
                    )

                if len(refresh_times) != refresh_before + 1:
                    raise RuntimeError(
                        "Unexpected index refresh call count."
                    )

                total_times.append(elapsed)

                measured_embedding_times.append(
                    sum(embedding_times[embedding_before:])
                )

                measured_refresh_times.append(
                    sum(refresh_times[refresh_before:])
                )

                measured_sql_times.append(
                    sql_seconds - sql_before
                )

                measured_sql_counts.append(
                    sql_statements - statements_before
                )

                print(
                    f"Run {index + 1}: "
                    f"total={ms(elapsed)} ms, "
                    f"embedding={ms(measured_embedding_times[-1])} ms, "
                    f"refresh={ms(measured_refresh_times[-1])} ms, "
                    f"SQL={ms(measured_sql_times[-1])} ms"
                )

            if index_manager.get_product_count(tenant.id) != active_count:
                raise RuntimeError("Loaded index product count changed.")

            report.update({
                "tenant_id": str(tenant.id),
                "active_product_count": active_count,
                "database_identity": {
                    "database": identity[0],
                    "role": identity[1],
                    "read_only": identity[2],
                },
                "cold": {
                    "total_ms": ms(cold_total),
                    "embedding_ms": ms(cold_embedding),
                    "snapshot_refresh_ms": ms(cold_refresh),
                    "sql_cursor_execution_ms": ms(cold_sql),
                    "sql_statement_count": cold_statement_count,
                    "candidate_count": len(cold_results),
                },
                "warm": {
                    "total": summary(total_times),
                    "embedding": summary(measured_embedding_times),
                    "snapshot_refresh": summary(measured_refresh_times),
                    "sql_cursor_execution": summary(measured_sql_times),
                    "sql_statement_counts": measured_sql_counts,
                    "candidate_count": LIMIT,
                },
                "index_loaded_after_benchmark": (
                    index_manager.is_tenant_loaded(tenant.id)
                ),
                "indexed_product_count": (
                    index_manager.get_product_count(tenant.id)
                ),
            })

    report["model_initialization_ms"] = model_init_ms
    report["status"] = "passed"

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%SZ"
    )

    output_path = (
        RESULTS_DIR
        / f"bamo_semantic_retrieval_{timestamp}.json"
    )

    output_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n========== BENCHMARK SUMMARY ==========")
    print("Cold total:", report["cold"]["total_ms"], "ms")
    print(
        "Warm total median:",
        report["warm"]["total"]["median_ms"],
        "ms",
    )
    print(
        "Warm embedding median:",
        report["warm"]["embedding"]["median_ms"],
        "ms",
    )
    print(
        "Warm refresh median:",
        report["warm"]["snapshot_refresh"]["median_ms"],
        "ms",
    )
    print(
        "Warm SQL median:",
        report["warm"]["sql_cursor_execution"]["median_ms"],
        "ms",
    )
    print("Report:", output_path)

finally:
    engine.dispose()
