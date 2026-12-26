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

BATCH_SIZES = [16, 32, 64, 128]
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


def build_database_url():
    env = dotenv_values(ROOT / ".env")
    raw_url = env.get("BAMO_MIGRATION_DATABASE_URL")

    if not raw_url:
        raise RuntimeError(
            "BAMO_MIGRATION_DATABASE_URL is missing."
        )

    url = make_url(raw_url).set(
        drivername="postgresql+psycopg",
        database=DATABASE_NAME,
    )

    if url.username != "bamo_migrator":
        raise RuntimeError("Expected bamo_migrator role.")

    if url.host not in ("localhost", "127.0.0.1"):
        raise RuntimeError("Unexpected database host.")

    return url


def main():
    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%SZ"
    )

    engine = create_engine(
        build_database_url(),
        pool_pre_ping=True,
    )

    report = {
        "benchmark": "MiniLM embedding batch-size comparison",
        "timestamp_utc": timestamp,
        "database": DATABASE_NAME,
        "database_role": "bamo_migrator",
        "database_transaction_read_only": True,
        "redis_access": False,
        "product_text_count": EXPECTED_PRODUCTS,
        "batch_sizes": BATCH_SIZES,
        "warmups_per_batch_size": WARMUPS,
        "repeats_per_batch_size": REPEATS,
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
                        "Database safety check failed."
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

                customer = session.scalar(
                    select(Customer).where(
                        Customer.tenant_id == tenant.id,
                        Customer.external_id == CUSTOMER_EXTERNAL_ID,
                        Customer.is_active.is_(True),
                    )
                )

                if customer is None:
                    raise RuntimeError(
                        "Benchmark customer not found."
                    )

                interaction_weight = case(
                    EVENT_WEIGHTS,
                    value=Event.event_type,
                    else_=0,
                )

                total_weight = func.sum(
                    interaction_weight
                ).label("interaction_weight")

                latest_interaction = func.max(
                    Event.occurred_at
                ).label("latest_interaction")

                statement = (
                    select(
                        Product,
                        total_weight,
                        latest_interaction,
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

                products = [row[0] for row in rows]
                product_texts = [
                    build_product_text(product)
                    for product in products
                ]

                if len(product_texts) != EXPECTED_PRODUCTS:
                    raise RuntimeError(
                        f"Expected {EXPECTED_PRODUCTS} product texts, "
                        f"received {len(product_texts)}."
                    )

                print("\n========== INPUT DATA ==========")
                print(f"Tenant: {tenant.slug}")
                print(f"Customer: {customer.external_id}")
                print(f"Product texts: {len(product_texts)}")
                print("Same input texts will be used for every batch size.")

                print("\n========== MODEL INITIALIZATION ==========")

                model_started = time.perf_counter()
                embedding_service = EmbeddingService()
                model_initialization_ms = (
                    time.perf_counter() - model_started
                ) * 1000

                print(
                    f"Model initialization: "
                    f"{model_initialization_ms:.3f} ms"
                )
                print(
                    f"Embedding dimension: "
                    f"{embedding_service.dimension}"
                )

                if embedding_service.dimension != 384:
                    raise RuntimeError(
                        "Unexpected embedding dimension."
                    )

                print("\n========== BATCH SIZE EXPERIMENT ==========")

                samples = {
                    batch_size: []
                    for batch_size in BATCH_SIZES
                }

                reference_embedding = None

                total_rounds = WARMUPS + REPEATS

                for round_index in range(total_rounds):
                    rotated_sizes = (
                        BATCH_SIZES[round_index % len(BATCH_SIZES):]
                        + BATCH_SIZES[:round_index % len(BATCH_SIZES)]
                    )

                    is_warmup = round_index < WARMUPS

                    print(
                        f"\n{'Warmup' if is_warmup else 'Measured'} "
                        f"round {round_index + 1}"
                    )

                    for batch_size in rotated_sizes:
                        started = time.perf_counter()

                        embeddings = embedding_service.encode(
                            product_texts,
                            batch_size=batch_size,
                        )

                        elapsed_ms = (
                            time.perf_counter() - started
                        ) * 1000

                        embeddings = np.asarray(
                            embeddings,
                            dtype=np.float32,
                        )

                        expected_shape = (
                            EXPECTED_PRODUCTS,
                            384,
                        )

                        if embeddings.shape != expected_shape:
                            raise RuntimeError(
                                f"Batch {batch_size}: unexpected shape "
                                f"{embeddings.shape}."
                            )

                        if not np.isfinite(embeddings).all():
                            raise RuntimeError(
                                f"Batch {batch_size}: non-finite values."
                            )

                        row_norms = np.linalg.norm(
                            embeddings,
                            axis=1,
                        )

                        if not np.allclose(
                            row_norms,
                            1.0,
                            atol=1e-4,
                        ):
                            raise RuntimeError(
                                f"Batch {batch_size}: embeddings "
                                "are not normalized."
                            )

                        if reference_embedding is None:
                            reference_embedding = embeddings.copy()

                        max_difference = float(
                            np.max(
                                np.abs(
                                    embeddings - reference_embedding
                                )
                            )
                        )

                        if not is_warmup:
                            samples[batch_size].append(elapsed_ms)

                        label = (
                            "warmup"
                            if is_warmup
                            else f"run {len(samples[batch_size])}"
                        )

                        print(
                            f"  Batch {batch_size:>3}: "
                            f"{elapsed_ms:>9.3f} ms "
                            f"({label}) | "
                            f"max difference from reference: "
                            f"{max_difference:.8f}"
                        )

                print("\n========== RESULTS ==========")

                baseline_median = statistics.median(
                    samples[32]
                )

                for batch_size in BATCH_SIZES:
                    result = {
                        "batch_size": batch_size,
                        "latency": summarize(samples[batch_size]),
                        "speedup_vs_batch_32": round(
                            baseline_median
                            / statistics.median(samples[batch_size]),
                            3,
                        ),
                        "embedding_dimension": 384,
                        "product_count": EXPECTED_PRODUCTS,
                    }

                    report["results"].append(result)

                    print(
                        f"Batch {batch_size:>3}: "
                        f"median "
                        f"{result['latency']['median_ms']:>9.3f} ms | "
                        f"speedup vs 32: "
                        f"{result['speedup_vs_batch_32']:.3f}x"
                    )

                report["model_initialization_ms"] = round(
                    model_initialization_ms,
                    3,
                )

                report["comparison_note"] = (
                    "Speedup compares median latency with batch size 32. "
                    "Seven measured repetitions make p95 indicative only."
                )

        output_dir = ROOT / "benchmarks" / "results"
        output_dir.mkdir(parents=True, exist_ok=True)

        output_path = (
            output_dir
            / f"bamo_embedding_batch_sizes_{timestamp}.json"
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
