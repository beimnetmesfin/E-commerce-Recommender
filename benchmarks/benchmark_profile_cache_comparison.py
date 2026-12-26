import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import UUID

import numpy as np
from dotenv import dotenv_values
from sqlalchemy import create_engine, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from bamo.database.models import Tenant
from bamo.ml.embeddings.service import EmbeddingService
from bamo.ml.user_profiles.builder import UserProfileBuilder


ROOT = Path(r"C:\yebuna-recommender")
DATABASE_NAME = "bamo_perf_test"
TENANT_SLUG = "bamo-profile-performance-benchmark"
REPEATS = 5

CUSTOMERS = [
    ("1eabf7e1-668f-566f-b4ad-b0328f444f67", 2),
    ("32b25046-721a-5857-a1ad-311a9a42b1c9", 10),
    ("6ba4e29b-071d-5927-b528-153df41fef63", 50),
    ("803b45cf-2567-5709-a495-27c6d54f0de6", 100),
    ("6eabb3d7-1fc8-52cc-9407-c2f309a8ca5a", 150),
]

env = dotenv_values(ROOT / ".env")
raw_url = env.get("BAMO_MIGRATION_DATABASE_URL")

if not raw_url:
    raise RuntimeError("BAMO_MIGRATION_DATABASE_URL is missing.")

url = make_url(raw_url).set(
    drivername="postgresql+psycopg",
    database=DATABASE_NAME,
)

if (
    url.username != "bamo_migrator"
    or url.host not in {"localhost", "127.0.0.1"}
):
    raise RuntimeError("Database safety check failed.")

engine = create_engine(url, pool_pre_ping=True, hide_parameters=True)

report = {
    "benchmark": "profile_embedding_cache_vs_uncached",
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "database": DATABASE_NAME,
    "database_role": url.username,
    "tenant_slug": TENANT_SLUG,
    "repeats": REPEATS,
    "customers": [],
}

try:
    print("Initializing MiniLM...")
    embedding_service = EmbeddingService(expected_dimension=384)
    builder = UserProfileBuilder(
        embedding_service=embedding_service,
        max_history_products=100,
    )

    stats = {"calls": 0, "texts": 0}
    original_encode = embedding_service.encode
    original_cached = embedding_service.encode_cached_product_texts

    def counted_encode(texts, batch_size=32):
        stats["calls"] += 1
        stats["texts"] += len(texts)
        return original_encode(texts, batch_size=batch_size)

    embedding_service.encode = counted_encode

    def uncached_encode(texts, tenant_id, batch_size=32):
        return embedding_service.encode(texts, batch_size=batch_size)

    def measure(build_function, db, tenant_id, customer_id):
        samples = []
        last_profile = None

        for _ in range(REPEATS):
            started = perf_counter()
            profile = build_function(
                db=db,
                tenant_id=tenant_id,
                customer_id=customer_id,
            )
            samples.append((perf_counter() - started) * 1000)

            if profile is None:
                raise RuntimeError("Customer profile unexpectedly missing.")

            if profile.embedding.shape != (1, 384):
                raise RuntimeError(
                    f"Unexpected embedding shape: {profile.embedding.shape}"
                )

            last_profile = profile

        return samples, last_profile

    with Session(engine) as db:
        with db.begin():
            db.execute(text("SET TRANSACTION READ ONLY"))

            identity = db.execute(text("""
                SELECT current_database(),
                       current_user,
                       current_setting('transaction_read_only')
            """)).one()

            if identity != (DATABASE_NAME, "bamo_migrator", "on"):
                raise RuntimeError(f"Unexpected DB identity: {identity}")

            tenant = db.scalar(
                select(Tenant).where(Tenant.slug == TENANT_SLUG)
            )

            if tenant is None:
                raise RuntimeError("Benchmark tenant not found.")

            print("Database:", identity[0])
            print("Role:", identity[1])
            print("Read-only:", identity[2])
            print("Tenant:", tenant.id)

            for customer_id, expected_history in CUSTOMERS:
                customer_uuid = UUID(customer_id)

                # Prime this customer's profile texts in the cache.
                embedding_service.encode_cached_product_texts = original_cached

                warm_profile = builder.build(
                    db=db,
                    tenant_id=tenant.id,
                    customer_id=customer_uuid,
                )

                if warm_profile is None:
                    raise RuntimeError("Customer profile missing.")

                if len(warm_profile.interacted_product_ids) != expected_history:
                    raise RuntimeError("Customer history validation failed.")

                expected_text_count = min(expected_history, 100)

                if len(embedding_service._product_embedding_cache) < expected_text_count:
                    raise RuntimeError("Unexpected cache population.")

                # Warm cache measurements.
                cached_samples, cached_profile = measure(
                    builder.build,
                    db,
                    tenant.id,
                    customer_uuid,
                )

                # Bypass cache for model inference measurements.
                embedding_service.encode_cached_product_texts = uncached_encode

                before_calls = stats["calls"]
                before_texts = stats["texts"]

                uncached_samples, uncached_profile = measure(
                    builder.build,
                    db,
                    tenant.id,
                    customer_uuid,
                )

                uncached_calls = stats["calls"] - before_calls
                uncached_texts = stats["texts"] - before_texts

                # Confirm both paths produce equivalent profile vectors.
                if not np.allclose(
                    cached_profile.embedding,
                    uncached_profile.embedding,
                    rtol=1e-5,
                    atol=1e-6,
                ):
                    raise RuntimeError("Cached and uncached vectors differ.")

                embedding_service.encode_cached_product_texts = original_cached

                cached_median = statistics.median(cached_samples)
                uncached_median = statistics.median(uncached_samples)

                speedup = (
                    uncached_median / cached_median
                    if cached_median > 0
                    else None
                )

                row = {
                    "customer_id": customer_id,
                    "expected_history": expected_history,
                    "profile_embedding_texts": expected_text_count,
                    "cached_samples_ms": [round(x, 3) for x in cached_samples],
                    "uncached_samples_ms": [round(x, 3) for x in uncached_samples],
                    "cached_median_ms": round(cached_median, 3),
                    "uncached_median_ms": round(uncached_median, 3),
                    "speedup_ratio": round(speedup, 2) if speedup else None,
                    "uncached_inference_calls": uncached_calls,
                    "uncached_inference_texts": uncached_texts,
                    "vectors_equivalent": True,
                }

                report["customers"].append(row)

                print(
                    f"History {expected_history:3}: "
                    f"cached={cached_median:.2f} ms, "
                    f"uncached={uncached_median:.2f} ms, "
                    f"speedup={speedup:.2f}x, "
                    f"inference_texts={uncached_texts}"
                )

    report["total_uncached_inference_calls"] = stats["calls"]
    report["total_uncached_inference_texts"] = stats["texts"]
    report["final_cache_entries"] = len(
        embedding_service._product_embedding_cache
    )
    report["status"] = "passed"

    results_dir = ROOT / "benchmarks" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_path = results_dir / (
        f"bamo_profile_cache_comparison_{timestamp}.json"
    )

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n========== TOTALS ==========")
    print("Uncached inference calls:", stats["calls"])
    print("Uncached inference texts:", stats["texts"])
    print("Final cache entries:", report["final_cache_entries"])
    print("Report:", report_path)

finally:
    engine.dispose()
