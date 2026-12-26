import json
import time
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from dotenv import dotenv_values
from sqlalchemy import create_engine, event, func, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from bamo.database.models import Product, Tenant
from bamo.ml.embeddings.service import EmbeddingService
from bamo.ml.vector_store.index_manager import IndexManager
from bamo.ml.workers.tenant_index_builder import TenantIndexBuilder


ROOT = Path(r"C:\yebuna-recommender")
DATABASE_NAME = "bamo_perf_test"
TENANT_SLUG = "bamo-profile-performance-benchmark"

STORAGE_DIR = ROOT / "benchmarks" / "tenant_index_storage"
RESULTS_DIR = ROOT / "benchmarks" / "results"

DIMENSION = 384
PRODUCT_BATCH_SIZE = 500
EMBEDDING_BATCH_SIZE = 32


def milliseconds(seconds):
    return round(seconds * 1000, 3)


if STORAGE_DIR.exists():
    raise RuntimeError(
        f"Benchmark storage already exists; refusing to overwrite: "
        f"{STORAGE_DIR}"
    )

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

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

sql_cursor_seconds = 0.0
sql_statement_count = 0


@event.listens_for(engine, "before_cursor_execute")
def before_cursor_execute(
    connection,
    cursor,
    statement,
    parameters,
    context,
    executemany,
):
    context._bamo_benchmark_start = perf_counter()


@event.listens_for(engine, "after_cursor_execute")
def after_cursor_execute(
    connection,
    cursor,
    statement,
    parameters,
    context,
    executemany,
):
    global sql_cursor_seconds, sql_statement_count

    started = getattr(context, "_bamo_benchmark_start", None)

    if started is not None:
        sql_cursor_seconds += perf_counter() - started
        sql_statement_count += 1


report = {
    "benchmark": "tenant_index_build",
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "database": DATABASE_NAME,
    "database_role": url.username,
    "tenant_slug": TENANT_SLUG,
    "dimension": DIMENSION,
    "product_batch_size": PRODUCT_BATCH_SIZE,
    "embedding_batch_size": EMBEDDING_BATCH_SIZE,
    "storage_directory": str(STORAGE_DIR),
}

try:
    print("\n========== MODEL INITIALIZATION ==========")

    model_start = perf_counter()
    embedding_service = EmbeddingService(
        expected_dimension=DIMENSION
    )
    model_init_seconds = perf_counter() - model_start

    print("Model:", embedding_service.model_name)
    print("Dimension:", embedding_service.dimension)
    print("Initialization:", milliseconds(model_init_seconds), "ms")

    embedding_seconds = 0.0
    embedding_calls = 0
    embedded_text_count = 0

    original_encode = embedding_service.encode

    def timed_encode(texts, batch_size=32):
        global embedding_seconds, embedding_calls
        global embedded_text_count

        started = perf_counter()

        try:
            result = original_encode(
                texts,
                batch_size=batch_size,
            )
            return result
        finally:
            embedding_seconds += perf_counter() - started
            embedding_calls += 1
            embedded_text_count += len(texts)

    embedding_service.encode = timed_encode

    index_manager = IndexManager(
        dimension=DIMENSION,
        storage_dir=STORAGE_DIR,
    )

    builder = TenantIndexBuilder(
        embedding_service=embedding_service,
        index_manager=index_manager,
        product_batch_size=PRODUCT_BATCH_SIZE,
        embedding_batch_size=EMBEDDING_BATCH_SIZE,
    )

    print("\n========== DATABASE AND INDEX BUILD ==========")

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
                select(Tenant).where(
                    Tenant.slug == TENANT_SLUG
                )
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
            print("Tenant UUID:", tenant.id)
            print("Active products:", active_count)

            build_start = perf_counter()

            snapshot_path = builder.build_tenant_index(
                db=session,
                tenant_id=tenant.id,
            )

            build_seconds = perf_counter() - build_start

            indexed_count = index_manager.get_product_count(
                tenant.id
            )

            if indexed_count != active_count:
                raise RuntimeError(
                    f"Index count mismatch: {indexed_count} "
                    f"versus {active_count} active products."
                )

            print("\nIndex build completed.")
            print("Indexed products:", indexed_count)
            print("Snapshot:", snapshot_path)

            print("\n========== COLD SNAPSHOT LOAD ==========")

            cold_manager = IndexManager(
                dimension=DIMENSION,
                storage_dir=STORAGE_DIR,
            )

            cold_start = perf_counter()

            refreshed = cold_manager.refresh_tenant(tenant.id)

            cold_load_seconds = perf_counter() - cold_start

            if not refreshed:
                raise RuntimeError(
                    "Expected a new manager to load the snapshot."
                )

            cold_count = cold_manager.get_product_count(tenant.id)

            if cold_count != active_count:
                raise RuntimeError(
                    f"Cold-loaded index count mismatch: {cold_count}"
                )

            print("Cold load:", milliseconds(cold_load_seconds), "ms")
            print("Loaded products:", cold_count)

            print("\n========== WARM SNAPSHOT REFRESH ==========")

            warm_start = perf_counter()

            warm_refreshed = cold_manager.refresh_tenant(tenant.id)

            warm_refresh_seconds = perf_counter() - warm_start

            if warm_refreshed:
                raise RuntimeError(
                    "Warm refresh unexpectedly reloaded an unchanged index."
                )

            print(
                "Warm refresh:",
                milliseconds(warm_refresh_seconds),
                "ms",
            )
            print("Reload performed:", warm_refreshed)

            report.update({
                "tenant_id": str(tenant.id),
                "active_product_count": active_count,
                "indexed_product_count": indexed_count,
                "database_identity": {
                    "database": identity[0],
                    "role": identity[1],
                    "read_only": identity[2],
                },
                "build_total_ms": milliseconds(build_seconds),
                "sql_cursor_execution_ms": milliseconds(
                    sql_cursor_seconds
                ),
                "sql_statement_count": sql_statement_count,
                "embedding_ms": milliseconds(embedding_seconds),
                "embedding_calls": embedding_calls,
                "embedded_text_count": embedded_text_count,
                "cold_snapshot_load_ms": milliseconds(
                    cold_load_seconds
                ),
                "warm_snapshot_refresh_ms": milliseconds(
                    warm_refresh_seconds
                ),
                "snapshot_directory": str(snapshot_path),
            })

    report["model_initialization_ms"] = milliseconds(
        model_init_seconds
    )

    snapshot_files = [
        path
        for path in STORAGE_DIR.rglob("*")
        if path.is_file()
    ]

    report["snapshot_file_count"] = len(snapshot_files)
    report["snapshot_total_bytes"] = sum(
        path.stat().st_size for path in snapshot_files
    )
    report["snapshot_total_mib"] = round(
        report["snapshot_total_bytes"] / (1024 * 1024),
        4,
    )

    report["build_residual_ms"] = round(
        report["build_total_ms"]
        - report["sql_cursor_execution_ms"]
        - report["embedding_ms"],
        3,
    )

    report["status"] = "passed"

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%SZ"
    )

    output_path = (
        RESULTS_DIR
        / f"bamo_tenant_index_build_{timestamp}.json"
    )

    output_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n========== BENCHMARK SUMMARY ==========")
    print("Model initialization:", report["model_initialization_ms"], "ms")
    print("Total build:", report["build_total_ms"], "ms")
    print("SQL cursor execution:", report["sql_cursor_execution_ms"], "ms")
    print("Embedding:", report["embedding_ms"], "ms")
    print("Embedding calls:", report["embedding_calls"])
    print("Texts embedded:", report["embedded_text_count"])
    print("Cold snapshot load:", report["cold_snapshot_load_ms"], "ms")
    print("Warm refresh:", report["warm_snapshot_refresh_ms"], "ms")
    print("Snapshot size:", report["snapshot_total_mib"], "MiB")
    print("Snapshot files:", report["snapshot_file_count"])
    print("Build residual:", report["build_residual_ms"], "ms")
    print("Report:", output_path)

finally:
    engine.dispose()
