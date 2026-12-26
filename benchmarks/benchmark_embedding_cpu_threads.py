import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from dotenv import dotenv_values
from sqlalchemy import case, create_engine, desc, func, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from bamo.database.models import Customer, Event, Product, Tenant
from bamo.ml.embeddings.service import EmbeddingService
from bamo.ml.feature_engineering.product_text import build_product_text
from bamo.recommendation.analytics.repository import EVENT_WEIGHTS


ROOT = Path(r"C:\yebuna-recommender")
DATABASE_NAME = "bamo_perf_test"
TENANT_SLUG = "bamo-profile-performance-benchmark"
CUSTOMER_EXTERNAL_ID = "profile-customer-100"

THREAD_COUNTS = [1, 2, 4, 8]
BATCH_SIZE = 32
WARMUPS = 2
REPEATS = 7
EXPECTED_PRODUCTS = 100


def summarize(values):
    return {
        "min_ms": round(float(min(values)), 3),
        "median_ms": round(float(statistics.median(values)), 3),
        "max_ms": round(float(max(values)), 3),
        "p95_ms": round(float(np.percentile(values, 95)), 3),
    }


def main():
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

    try:
        with Session(engine) as session:
            with session.begin():
                session.execute(text("SET TRANSACTION READ ONLY"))

                identity = session.execute(text("""
                    SELECT current_database(), current_user,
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
                    raise RuntimeError("Database safety check failed.")

                tenant = session.scalar(
                    select(Tenant).where(Tenant.slug == TENANT_SLUG)
                )

                customer = session.scalar(
                    select(Customer).where(
                        Customer.tenant_id == tenant.id,
                        Customer.external_id == CUSTOMER_EXTERNAL_ID,
                        Customer.is_active.is_(True),
                    )
                )

                if tenant is None or customer is None:
                    raise RuntimeError("Benchmark records not found.")

                weight = case(
                    EVENT_WEIGHTS,
                    value=Event.event_type,
                    else_=0,
                )

                statement = (
                    select(
                        Product,
                        func.sum(weight).label("interaction_weight"),
                        func.max(Event.occurred_at).label(
                            "latest_interaction"
                        ),
                    )
                    .select_from(Event)
                    .join(
                        Product,
                        (Product.id == Event.product_id)
                        & (Product.tenant_id == Event.tenant_id),
                    )
                    .where(
                        Event.tenant_id == tenant.id,
                        Event.customer_id == customer.id,
                        Product.tenant_id == tenant.id,
                        Product.is_active.is_(True),
                    )
                    .group_by(Product.id)
                    .order_by(
                        desc("interaction_weight"),
                        desc("latest_interaction"),
                        Product.id,
                    )
                    .limit(EXPECTED_PRODUCTS)
                )

                rows = session.execute(statement).all()
                product_texts = [
                    build_product_text(row[0])
                    for row in rows
                ]

                if len(product_texts) != EXPECTED_PRODUCTS:
                    raise RuntimeError(
                        f"Expected 100 product texts, got "
                        f"{len(product_texts)}."
                    )

                print("\n========== MODEL INITIALIZATION ==========")
                original_threads = torch.get_num_threads()
                print(f"Initial PyTorch threads: {original_threads}")

                service = EmbeddingService()

                print(f"Embedding dimension: {service.dimension}")

                results = {
                    count: []
                    for count in THREAD_COUNTS
                }

                reference = None
                total_rounds = WARMUPS + REPEATS

                print("\n========== CPU THREAD EXPERIMENT ==========")

                for round_index in range(total_rounds):
                    rotation = round_index % len(THREAD_COUNTS)
                    order = (
                        THREAD_COUNTS[rotation:]
                        + THREAD_COUNTS[:rotation]
                    )

                    warmup = round_index < WARMUPS

                    print(
                        f"\n{'Warmup' if warmup else 'Measured'} "
                        f"round {round_index + 1}"
                    )

                    for thread_count in order:
                        torch.set_num_threads(thread_count)

                        started = time.perf_counter()

                        embeddings = service.encode(
                            product_texts,
                            batch_size=BATCH_SIZE,
                        )

                        elapsed_ms = (
                            time.perf_counter() - started
                        ) * 1000

                        embeddings = np.asarray(
                            embeddings,
                            dtype=np.float32,
                        )

                        if embeddings.shape != (100, 384):
                            raise RuntimeError(
                                f"Unexpected embedding shape: "
                                f"{embeddings.shape}"
                            )

                        if not np.isfinite(embeddings).all():
                            raise RuntimeError(
                                "Non-finite embedding values."
                            )

                        norms = np.linalg.norm(embeddings, axis=1)

                        if not np.allclose(
                            norms, 1.0, atol=1e-4
                        ):
                            raise RuntimeError(
                                "Embedding normalization failed."
                            )

                        if reference is None:
                            reference = embeddings.copy()

                        difference = float(
                            np.max(np.abs(embeddings - reference))
                        )

                        if not warmup:
                            results[thread_count].append(elapsed_ms)

                        label = (
                            "warmup"
                            if warmup
                            else f"run {len(results[thread_count])}"
                        )

                        print(
                            f"  Threads {thread_count}: "
                            f"{elapsed_ms:.3f} ms "
                            f"({label}), "
                            f"max difference {difference:.8f}"
                        )

                print("\n========== RESULTS ==========")

                baseline = statistics.median(results[4])

                report_results = []

                for thread_count in THREAD_COUNTS:
                    summary = summarize(results[thread_count])

                    speedup = round(
                        baseline / statistics.median(
                            results[thread_count]
                        ),
                        3,
                    )

                    report_results.append({
                        "threads": thread_count,
                        "latency": summary,
                        "speedup_vs_4_threads": speedup,
                    })

                    print(
                        f"Threads {thread_count}: "
                        f"median {summary['median_ms']:.3f} ms | "
                        f"speedup vs 4 threads: {speedup}x"
                    )

                torch.set_num_threads(original_threads)

                report = {
                    "benchmark": "MiniLM CPU thread comparison",
                    "timestamp_utc": datetime.now(
                        timezone.utc
                    ).isoformat(),
                    "database": DATABASE_NAME,
                    "read_only": True,
                    "products": EXPECTED_PRODUCTS,
                    "batch_size": BATCH_SIZE,
                    "warmups": WARMUPS,
                    "repeats": REPEATS,
                    "initial_torch_threads": original_threads,
                    "results": report_results,
                    "note": (
                        "Seven measured repetitions per setting. "
                        "P95 is indicative only."
                    ),
                }

        output_dir = ROOT / "benchmarks" / "results"
        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%SZ"
        )

        output_path = (
            output_dir
            / f"bamo_embedding_cpu_threads_{timestamp}.json"
        )

        output_path.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

        print("\n========== BENCHMARK COMPLETE ==========")
        print(f"Report: {output_path}")

    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
