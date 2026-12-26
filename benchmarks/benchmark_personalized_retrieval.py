import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from time import perf_counter
from uuid import UUID

from dotenv import dotenv_values
from sqlalchemy import create_engine, event, func, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

from bamo.database.models import Product, Tenant
from bamo.ml.embeddings.service import EmbeddingService
from bamo.ml.user_profiles.builder import UserProfileBuilder
from bamo.ml.vector_store.index_manager import IndexManager
from bamo.recommendation.candidate_generation.sources.personalized import (
    PersonalizedCandidateSource,
)
from bamo.recommendation.candidate_generation.sources.semantic import (
    SemanticCandidateSource,
)


ROOT = Path(r"C:\yebuna-recommender")
DATABASE_NAME = "bamo_perf_test"
TENANT_SLUG = "bamo-profile-performance-benchmark"

STORAGE_DIR = ROOT / "benchmarks" / "tenant_index_storage"
RESULTS_DIR = ROOT / "benchmarks" / "results"

DIMENSION = 384
LIMIT = 10
WARMUPS = 1
REPEATS = 5

CUSTOMERS = [
    {
        "customer_id": "1eabf7e1-668f-566f-b4ad-b0328f444f67",
        "expected_history": 2,
    },
    {
        "customer_id": "32b25046-721a-5857-a1ad-311a9a42b1c9",
        "expected_history": 10,
    },
    {
        "customer_id": "6ba4e29b-071d-5927-b528-153df41fef63",
        "expected_history": 50,
    },
    {
        "customer_id": "803b45cf-2567-5709-a495-27c6d54f0de6",
        "expected_history": 100,
    },
    {
        "customer_id": "6eabb3d7-1fc8-52cc-9407-c2f309a8ca5a",
        "expected_history": 150,
    },
]


def ms(seconds):
    return round(seconds * 1000, 3)


def summarize(values):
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
    "benchmark": "personalized_recommendation",
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "database": DATABASE_NAME,
    "database_role": url.username,
    "tenant_slug": TENANT_SLUG,
    "dimension": DIMENSION,
    "limit": LIMIT,
    "profile_history_limit": 100,
    "warmups": WARMUPS,
    "repeats": REPEATS,
    "storage_directory": str(STORAGE_DIR),
    "customers": [],
}

try:
    print("\n========== MODEL INITIALIZATION ==========")

    started = perf_counter()

    embedding_service = EmbeddingService(
        expected_dimension=DIMENSION
    )

    model_init_ms = ms(perf_counter() - started)

    print("Model:", embedding_service.model_name)
    print("Dimension:", embedding_service.dimension)
    print("Initialization:", model_init_ms, "ms")

    profile_builder = UserProfileBuilder(
        embedding_service=embedding_service,
        max_history_products=100,
    )

    index_manager = IndexManager(
        dimension=DIMENSION,
        storage_dir=STORAGE_DIR,
    )

    semantic_source = SemanticCandidateSource(
        embedding_service=embedding_service,
        index_manager=index_manager,
        session_factory=SessionFactory,
    )

    personalized_source = PersonalizedCandidateSource(
        profile_builder=profile_builder,
        semantic_source=semantic_source,
    )

    profile_times = []
    retrieval_times = []
    embedding_times = []
    embedding_text_counts = []
    refresh_times = []

    original_build = profile_builder.build

    def timed_build(*args, **kwargs):
        started = perf_counter()
        try:
            return original_build(*args, **kwargs)
        finally:
            profile_times.append(perf_counter() - started)

    profile_builder.build = timed_build

    original_cached_encode = (
        embedding_service.encode_cached_product_texts
    )

    def timed_cached_encode(texts, tenant_id, batch_size=32):
        started = perf_counter()
        try:
            return original_cached_encode(
                texts,
                tenant_id=tenant_id,
                batch_size=batch_size,
            )
        finally:
            embedding_times.append(perf_counter() - started)
            embedding_text_counts.append(len(texts))

    embedding_service.encode_cached_product_texts = timed_cached_encode

    original_retrieve = semantic_source.retrieve_by_embedding

    def timed_retrieve(*args, **kwargs):
        started = perf_counter()
        try:
            return original_retrieve(*args, **kwargs)
        finally:
            retrieval_times.append(perf_counter() - started)

    semantic_source.retrieve_by_embedding = timed_retrieve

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

            for customer_info in CUSTOMERS:
                customer_id = UUID(customer_info["customer_id"])
                expected_history = customer_info["expected_history"]

                print(
                    f"\n========== CUSTOMER HISTORY: "
                    f"{expected_history} =========="
                )

                customer_profile_times = []
                customer_retrieval_times = []
                customer_embedding_times = []
                customer_refresh_times = []
                customer_total_times = []
                customer_sql_times = []
                customer_sql_counts = []
                customer_embedding_counts = []
                customer_exclusion_counts = []

                def execute_recommendation():
                    return personalized_source.retrieve_personalized_products(
                        db=session,
                        tenant_id=tenant.id,
                        customer_id=customer_id,
                        limit=LIMIT,
                    )

                # First call also loads the tenant snapshot if necessary.
                sql_before = sql_seconds
                statements_before = sql_statements
                profile_before = len(profile_times)
                retrieval_before = len(retrieval_times)
                embedding_before = len(embedding_times)
                refresh_before = len(refresh_times)

                started = perf_counter()
                cold_results = execute_recommendation()
                cold_total = perf_counter() - started

                if not cold_results:
                    raise RuntimeError(
                        f"Customer {customer_id} returned no candidates."
                    )

                if len(cold_results) != LIMIT:
                    raise RuntimeError(
                        f"Expected {LIMIT} cold candidates, "
                        f"received {len(cold_results)}."
                    )

                if len(profile_times) != profile_before + 1:
                    raise RuntimeError("Unexpected profile build call count.")

                if len(retrieval_times) != retrieval_before + 1:
                    raise RuntimeError("Unexpected semantic retrieval count.")

                cold_profile = profile_times[-1]
                cold_retrieval = retrieval_times[-1]

                cold_profile_embedding_count = (
                    embedding_text_counts[-1]
                )

                if cold_profile_embedding_count != min(
                    expected_history, 100
                ):
                    raise RuntimeError(
                        "Unexpected profile embedding history size: "
                        f"{cold_profile_embedding_count}"
                    )

                # Verify all interacted products remain excluded,
                # including histories larger than the profile cap.
                profile = original_build(
                    db=session,
                    tenant_id=tenant.id,
                    customer_id=customer_id,
                )

                if profile is None:
                    raise RuntimeError("Expected a usable customer profile.")

                exclusion_count = len(profile.interacted_product_ids)

                if exclusion_count != expected_history:
                    raise RuntimeError(
                        f"Expected {expected_history} exclusion IDs, "
                        f"received {exclusion_count}."
                    )

                if profile.embedding.shape != (1, DIMENSION):
                    raise RuntimeError(
                        f"Unexpected profile shape: {profile.embedding.shape}"
                    )

                if not index_manager.is_tenant_loaded(tenant.id):
                    raise RuntimeError("Tenant index was not loaded.")

                print("Cold candidates:", len(cold_results))
                print("Cold total:", ms(cold_total), "ms")
                print("Cold profile build:", ms(cold_profile), "ms")
                print("Cold semantic retrieval:", ms(cold_retrieval), "ms")
                print("Profile embedding texts:", cold_profile_embedding_count)
                print("Excluded interacted products:", exclusion_count)

                # Warmup
                print("\nWarmup:")

                warmup_results = execute_recommendation()

                if len(warmup_results) != LIMIT:
                    raise RuntimeError("Warmup returned an unexpected count.")

                print("PASS")

                # Warm measurements
                print("\nWarm measurements:")

                for run_index in range(REPEATS):
                    sql_before = sql_seconds
                    statements_before = sql_statements
                    profile_before = len(profile_times)
                    retrieval_before = len(retrieval_times)
                    embedding_before = len(embedding_times)
                    refresh_before = len(refresh_times)

                    started = perf_counter()
                    results = execute_recommendation()
                    elapsed = perf_counter() - started

                    if len(results) != LIMIT:
                        raise RuntimeError(
                            f"Run {run_index + 1} returned "
                            f"{len(results)} candidates."
                        )

                    if len(profile_times) != profile_before + 1:
                        raise RuntimeError("Unexpected profile build count.")

                    if len(retrieval_times) != retrieval_before + 1:
                        raise RuntimeError("Unexpected retrieval count.")

                    if len(embedding_times) != embedding_before + 1:
                        raise RuntimeError("Unexpected embedding count.")

                    if len(refresh_times) != refresh_before + 1:
                        raise RuntimeError("Unexpected refresh count.")

                    if embedding_text_counts[-1] != min(
                        expected_history, 100
                    ):
                        raise RuntimeError(
                            "Unexpected profile embedding text count."
                        )

                    profile_elapsed = profile_times[-1]
                    retrieval_elapsed = retrieval_times[-1]
                    embedding_elapsed = embedding_times[-1]
                    refresh_elapsed = refresh_times[-1]
                    sql_elapsed = sql_seconds - sql_before
                    statement_count = sql_statements - statements_before

                    customer_total_times.append(elapsed)
                    customer_profile_times.append(profile_elapsed)
                    customer_retrieval_times.append(retrieval_elapsed)
                    customer_embedding_times.append(embedding_elapsed)
                    customer_refresh_times.append(refresh_elapsed)
                    customer_sql_times.append(sql_elapsed)
                    customer_sql_counts.append(statement_count)
                    customer_embedding_counts.append(
                        embedding_text_counts[-1]
                    )

                    print(
                        f"Run {run_index + 1}: "
                        f"total={ms(elapsed)} ms, "
                        f"profile={ms(profile_elapsed)} ms, "
                        f"retrieval={ms(retrieval_elapsed)} ms, "
                        f"embedding={ms(embedding_elapsed)} ms, "
                        f"refresh={ms(refresh_elapsed)} ms, "
                        f"SQL={ms(sql_elapsed)} ms"
                    )

                customer_report = {
                    "customer_id": str(customer_id),
                    "distinct_interacted_products": expected_history,
                    "profile_history_limit": 100,
                    "profile_embedding_text_count": min(
                        expected_history, 100
                    ),
                    "excluded_interacted_product_count": exclusion_count,
                    "profile_embedding_shape": [1, DIMENSION],
                    "cold": {
                        "total_ms": ms(cold_total),
                        "profile_build_ms": ms(cold_profile),
                        "semantic_retrieval_ms": ms(cold_retrieval),
                    },
                    "warm": {
                        "total": summarize(customer_total_times),
                        "profile_build": summarize(customer_profile_times),
                        "semantic_retrieval": summarize(
                            customer_retrieval_times
                        ),
                        "profile_embedding": summarize(
                            customer_embedding_times
                        ),
                        "snapshot_refresh": summarize(
                            customer_refresh_times
                        ),
                        "sql_cursor_execution": summarize(
                            customer_sql_times
                        ),
                        "sql_statement_counts": customer_sql_counts,
                        "embedding_text_counts": customer_embedding_counts,
                        "candidate_count": LIMIT,
                    },
                }

                report["customers"].append(customer_report)

                print("\nCustomer summary:")
                print(
                    "Warm total median:",
                    customer_report["warm"]["total"]["median_ms"],
                    "ms",
                )
                print(
                    "Warm profile median:",
                    customer_report["warm"]["profile_build"]["median_ms"],
                    "ms",
                )
                print(
                    "Warm retrieval median:",
                    customer_report["warm"]["semantic_retrieval"]["median_ms"],
                    "ms",
                )

            if index_manager.get_product_count(tenant.id) != active_count:
                raise RuntimeError("Loaded index product count changed.")

            report["indexed_product_count"] = (
                index_manager.get_product_count(tenant.id)
            )
            report["index_loaded_after_benchmark"] = (
                index_manager.is_tenant_loaded(tenant.id)
            )

    report["model_initialization_ms"] = model_init_ms
    report["status"] = "passed"

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%SZ"
    )

    output_path = (
        RESULTS_DIR
        / f"bamo_personalized_retrieval_{timestamp}.json"
    )

    output_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n========== FINAL SUMMARY ==========")

    for customer in report["customers"]:
        warm = customer["warm"]

        print(
            f"History {customer['distinct_interacted_products']:>3}: "
            f"total={warm['total']['median_ms']} ms, "
            f"profile={warm['profile_build']['median_ms']} ms, "
            f"retrieval={warm['semantic_retrieval']['median_ms']} ms, "
            f"embedding={warm['profile_embedding']['median_ms']} ms"
        )

    print("\nModel initialization:", model_init_ms, "ms")
    print("Indexed products:", report["indexed_product_count"])
    print("Report:", output_path)

finally:
    engine.dispose()
