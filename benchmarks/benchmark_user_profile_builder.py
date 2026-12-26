import json
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sqlalchemy
import torch
from dotenv import dotenv_values
from sqlalchemy import create_engine, event, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from bamo.database.models import Customer, Tenant
from bamo.ml.embeddings.service import EmbeddingService
from bamo.ml.user_profiles.builder import UserProfileBuilder


ROOT = Path(r"C:\yebuna-recommender")
DATABASE_NAME = "bamo_perf_test"
TENANT_SLUG = "bamo-profile-performance-benchmark"

HISTORY_SIZES = [2, 10, 50, 100, 150]
WARMUPS = 2
REPEATS = 7
MAX_HISTORY_PRODUCTS = 100


def percentile(values, percent):
    return float(np.percentile(values, percent))


def summarize(values):
    return {
        "min_ms": round(float(min(values)), 3),
        "median_ms": round(float(statistics.median(values)), 3),
        "max_ms": round(float(max(values)), 3),
        "p95_ms": round(percentile(values, 95), 3),
    }


def build_database_url():
    env = dotenv_values(ROOT / ".env")
    raw_url = env.get("BAMO_MIGRATION_DATABASE_URL")

    if not raw_url:
        raise RuntimeError(
            "BAMO_MIGRATION_DATABASE_URL is missing from .env."
        )

    url = make_url(raw_url).set(
        drivername="postgresql+psycopg",
        database=DATABASE_NAME,
    )

    if url.username != "bamo_migrator":
        raise RuntimeError("Expected bamo_migrator database role.")

    if url.host not in ("localhost", "127.0.0.1"):
        raise RuntimeError("Unexpected database host.")

    return url


class TimedEmbeddingService:
    def __init__(self, service):
        self.service = service
        self.dimension = service.dimension
        self.elapsed_ms = []
        self.product_counts = []

    def encode(self, texts, batch_size=32):
        started = time.perf_counter()

        try:
            return self.service.encode(
                texts,
                batch_size=batch_size,
            )
        finally:
            self.elapsed_ms.append(
                (time.perf_counter() - started) * 1000
            )
            self.product_counts.append(len(texts))


def main():
    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%SZ"
    )

    database_url = build_database_url()
    engine = create_engine(
        database_url,
        pool_pre_ping=True,
    )

    sql_state = {
        "enabled": False,
        "elapsed_ms": [],
        "statement_count": 0,
    }

    def before_cursor_execute(
        conn, cursor, statement, parameters, context, executemany
    ):
        if sql_state["enabled"]:
            context._bamo_benchmark_started = time.perf_counter()

    def after_cursor_execute(
        conn, cursor, statement, parameters, context, executemany
    ):
        if sql_state["enabled"]:
            started = getattr(
                context,
                "_bamo_benchmark_started",
                None,
            )

            if started is not None:
                elapsed = (
                    time.perf_counter() - started
                ) * 1000

                sql_state["elapsed_ms"].append(elapsed)
                sql_state["statement_count"] += 1

    event.listen(
        engine,
        "before_cursor_execute",
        before_cursor_execute,
    )
    event.listen(
        engine,
        "after_cursor_execute",
        after_cursor_execute,
    )

    report = {
        "benchmark": "UserProfileBuilder PostgreSQL performance",
        "timestamp_utc": timestamp,
        "database": DATABASE_NAME,
        "database_role": "bamo_migrator",
        "database_access": True,
        "database_transaction_read_only": True,
        "redis_access": False,
        "warmups": WARMUPS,
        "repeats": REPEATS,
        "max_history_products": MAX_HISTORY_PRODUCTS,
        "history_sizes": HISTORY_SIZES,
        "environment": {
            "platform": platform.platform(),
            "python": sys.version,
            "sqlalchemy": sqlalchemy.__version__,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "torch_threads": torch.get_num_threads(),
            "cuda_available": torch.cuda.is_available(),
        },
        "results": [],
    }

    try:
        with Session(engine) as session:
            with session.begin():
                session.execute(
                    text("SET TRANSACTION READ ONLY")
                )

                identity = session.execute(text("""
                    SELECT
                        current_database(),
                        current_user,
                        current_setting('transaction_read_only')
                """)).one()

                print("========== DATABASE SAFETY ==========")
                print(f"Database: {identity[0]}")
                print(f"Role: {identity[1]}")
                print(f"Read only: {identity[2]}")

                if identity != (
                    DATABASE_NAME,
                    "bamo_migrator",
                    "on",
                ):
                    raise RuntimeError(
                        "Database safety verification failed."
                    )

                tenant = session.scalar(
                    select(Tenant).where(
                        Tenant.slug == TENANT_SLUG
                    )
                )

                if tenant is None:
                    raise RuntimeError(
                        "Benchmark tenant not found."
                    )

                customers = {}

                for history_size in HISTORY_SIZES:
                    external_id = (
                        f"profile-customer-{history_size}"
                    )

                    customer = session.scalar(
                        select(Customer).where(
                            Customer.tenant_id == tenant.id,
                            Customer.external_id == external_id,
                            Customer.is_active.is_(True),
                        )
                    )

                    if customer is None:
                        raise RuntimeError(
                            f"Customer not found: {external_id}"
                        )

                    customers[history_size] = customer

                print("\n========== MODEL INITIALIZATION ==========")

                model_started = time.perf_counter()
                real_embedding_service = EmbeddingService()
                model_initialization_ms = (
                    time.perf_counter() - model_started
                ) * 1000

                print(
                    "Model initialization: "
                    f"{model_initialization_ms:.3f} ms"
                )
                print(
                    "Embedding dimension: "
                    f"{real_embedding_service.dimension}"
                )

                timed_embedding = TimedEmbeddingService(
                    real_embedding_service
                )

                builder = UserProfileBuilder(
                    timed_embedding,
                    max_history_products=MAX_HISTORY_PRODUCTS,
                )

                print("\n========== PROFILE BENCHMARK ==========")

                for history_size in HISTORY_SIZES:
                    customer = customers[history_size]

                    total_times = []
                    sql_times = []
                    sql_counts = []
                    embedding_times = []
                    embedded_counts = []
                    exclusion_counts = []

                    print(
                        f"\nTesting customer history: "
                        f"{history_size} products"
                    )

                    for iteration in range(
                        WARMUPS + REPEATS
                    ):
                        timed_embedding.elapsed_ms.clear()
                        timed_embedding.product_counts.clear()

                        sql_state["elapsed_ms"].clear()
                        sql_state["statement_count"] = 0

                        sql_state["enabled"] = True
                        started = time.perf_counter()

                        try:
                            profile = builder.build(
                                db=session,
                                tenant_id=tenant.id,
                                customer_id=customer.id,
                            )
                        finally:
                            total_ms = (
                                time.perf_counter() - started
                            ) * 1000
                            sql_state["enabled"] = False

                        if profile is None:
                            raise RuntimeError(
                                f"Profile missing for history "
                                f"{history_size}."
                            )

                        exclusion_count = len(
                            profile.interacted_product_ids
                        )

                        embedding = np.asarray(
                            profile.embedding
                        )

                        if embedding.shape != (1, 384):
                            raise RuntimeError(
                                f"Unexpected embedding shape: "
                                f"{embedding.shape}"
                            )

                        if not np.isfinite(embedding).all():
                            raise RuntimeError(
                                "Profile embedding contains "
                                "non-finite values."
                            )

                        vector_norm = float(
                            np.linalg.norm(embedding)
                        )

                        if not np.isclose(
                            vector_norm,
                            1.0,
                            atol=1e-4,
                        ):
                            raise RuntimeError(
                                f"Unexpected vector norm: "
                                f"{vector_norm}"
                            )

                        embedded_count = sum(
                            timed_embedding.product_counts
                        )

                        if exclusion_count != history_size:
                            raise RuntimeError(
                                f"Expected {history_size} exclusion "
                                f"IDs, received {exclusion_count}."
                            )

                        expected_embedded = min(
                            history_size,
                            MAX_HISTORY_PRODUCTS,
                        )

                        if embedded_count != expected_embedded:
                            raise RuntimeError(
                                f"Expected {expected_embedded} "
                                f"embedded products, received "
                                f"{embedded_count}."
                            )

                        if iteration < WARMUPS:
                            print(
                                f"  Warmup {iteration + 1}: "
                                f"{total_ms:.3f} ms"
                            )
                            continue

                        total_times.append(total_ms)
                        sql_times.append(
                            sum(sql_state["elapsed_ms"])
                        )
                        sql_counts.append(
                            sql_state["statement_count"]
                        )
                        embedding_times.append(
                            sum(timed_embedding.elapsed_ms)
                        )
                        embedded_counts.append(
                            embedded_count
                        )
                        exclusion_counts.append(
                            exclusion_count
                        )

                        print(
                            f"  Run {len(total_times)}: "
                            f"{total_ms:.3f} ms "
                            f"(SQL "
                            f"{sum(sql_state['elapsed_ms']):.3f} ms, "
                            f"embedding "
                            f"{sum(timed_embedding.elapsed_ms):.3f} ms)"
                        )

                    result = {
                        "history_size": history_size,
                        "expected_embedded_products": min(
                            history_size,
                            MAX_HISTORY_PRODUCTS,
                        ),
                        "actual_embedded_products": int(
                            statistics.median(embedded_counts)
                        ),
                        "actual_exclusion_ids": int(
                            statistics.median(exclusion_counts)
                        ),
                        "total_latency": summarize(total_times),
                        "sql_execution_latency": summarize(sql_times),
                        "embedding_latency": summarize(
                            embedding_times
                        ),
                        "sql_statement_count_median": float(
                            statistics.median(sql_counts)
                        ),
                        "vector_dimension": 384,
                        "vector_normalized": True,
                    }

                    report["results"].append(result)

                    print(
                        f"  Median total: "
                        f"{result['total_latency']['median_ms']:.3f} ms"
                    )
                    print(
                        f"  Median SQL: "
                        f"{result['sql_execution_latency']['median_ms']:.3f} ms"
                    )
                    print(
                        f"  Median embedding: "
                        f"{result['embedding_latency']['median_ms']:.3f} ms"
                    )

                report["model_initialization_ms"] = round(
                    model_initialization_ms,
                    3,
                )

        output_dir = ROOT / "benchmarks" / "results"
        output_dir.mkdir(parents=True, exist_ok=True)

        output_path = (
            output_dir
            / f"bamo_user_profile_postgres_{timestamp}.json"
        )

        output_path.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

        print("\n========== BENCHMARK COMPLETE ==========")
        print(f"Report: {output_path}")

        print("\n========== SUMMARY ==========")

        for result in report["results"]:
            print(
                f"History {result['history_size']:>3}: "
                f"total median "
                f"{result['total_latency']['median_ms']:>9.3f} ms | "
                f"SQL median "
                f"{result['sql_execution_latency']['median_ms']:>8.3f} ms | "
                f"embedding median "
                f"{result['embedding_latency']['median_ms']:>8.3f} ms | "
                f"embedded "
                f"{result['actual_embedded_products']:>3}"
            )

    finally:
        sql_state["enabled"] = False
        engine.dispose()


if __name__ == "__main__":
    main()
