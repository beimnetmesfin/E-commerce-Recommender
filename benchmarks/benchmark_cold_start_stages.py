import statistics
import time
from pathlib import Path
from uuid import UUID

from dotenv import dotenv_values
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker

from bamo.recommendation.candidate_generation.sources.trending import (
    TrendingCandidateSource,
)
from bamo.recommendation.candidate_generation.sources.cold_start import (
    ColdStartCandidateSource,
)

DATABASE_NAME = "bamo_perf_test"
TENANT_ID = UUID("4af9c69c-5997-4239-9136-f1cb64686ec7")
LIMIT = 10
WARMUP = 30
ITERATIONS = 300

values = dotenv_values(".env")
database_url = values.get("BAMO_SECURITY_APP_DATABASE_URL")

if not database_url:
    raise RuntimeError(
        "BAMO_SECURITY_APP_DATABASE_URL is missing from .env"
    )

url = make_url(database_url).set(
    drivername="postgresql+psycopg",
    database=DATABASE_NAME,
)

engine = create_engine(
    url,
    pool_pre_ping=True,
    hide_parameters=True,
)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    expire_on_commit=False,
)

trending = TrendingCandidateSource()
cold_start = ColdStartCandidateSource(
    trending_source=trending,
)

def percentile(values, percent):
    position = round((len(values) - 1) * percent / 100)
    return values[position]

def measure(label, operation):
    samples = []

    for index in range(WARMUP + ITERATIONS):
        start = time.perf_counter()
        count = operation()
        elapsed = (time.perf_counter() - start) * 1000

        if count != LIMIT:
            raise RuntimeError(
                f"{label}: expected {LIMIT} products, got {count}"
            )

        if index >= WARMUP:
            samples.append(elapsed)

    ordered = sorted(samples)

    print(f"\n{label}")
    print(f"  Median: {statistics.median(samples):.3f} ms")
    print(f"  P95:    {percentile(ordered, 95):.3f} ms")
    print(f"  P99:    {percentile(ordered, 99):.3f} ms")

try:
    with engine.connect() as connection:
        database, role = connection.execute(
            text("SELECT current_database(), current_user")
        ).one()

    if database != DATABASE_NAME:
        raise RuntimeError("Unexpected database; benchmark stopped.")

    print("Database:", database)
    print("Role:", role)
    print("Benchmark tenant:", TENANT_ID)
    print("Warmup:", WARMUP)
    print("Iterations:", ITERATIONS)

    with SessionLocal() as session:
        with session.begin():
            results = trending.retrieve_trending_products(
                db=session,
                tenant_id=TENANT_ID,
                limit=LIMIT,
            )

            print("Initial trending result count:", len(results))

            if len(results) != LIMIT:
                raise RuntimeError(
                    "Benchmark fixture does not return 10 trending products."
                )

    def fresh_trending():
        with SessionLocal() as session:
            return len(
                trending.retrieve_trending_products(
                    db=session,
                    tenant_id=TENANT_ID,
                    limit=LIMIT,
                )
            )

    def fresh_cold_start():
        with SessionLocal() as session:
            return len(
                cold_start.retrieve_cold_start_products(
                    db=session,
                    tenant_id=TENANT_ID,
                    limit=LIMIT,
                )
            )

    with SessionLocal() as shared_session:
        def reused_trending():
            return len(
                trending.retrieve_trending_products(
                    db=shared_session,
                    tenant_id=TENANT_ID,
                    limit=LIMIT,
                )
            )

        def reused_cold_start():
            return len(
                cold_start.retrieve_cold_start_products(
                    db=shared_session,
                    tenant_id=TENANT_ID,
                    limit=LIMIT,
                )
            )

        measure("Trending retrieval — reused session", reused_trending)
        measure("Cold-start retrieval — reused session", reused_cold_start)

    measure("Trending retrieval — fresh session", fresh_trending)
    measure("Cold-start retrieval — fresh session", fresh_cold_start)

    print("\nDiagnostic completed successfully.")

finally:
    engine.dispose()
