import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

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
    "benchmark": "cross_customer_embedding_cache_reuse",
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "database": DATABASE_NAME,
    "database_role": url.username,
    "customers": [],
}

try:
    print("Initializing MiniLM embedding service...")
    embedding_service = EmbeddingService(expected_dimension=384)
    builder = UserProfileBuilder(
        embedding_service=embedding_service,
        max_history_products=100,
    )

    inference_stats = {"calls": 0, "texts": 0}
    original_encode = embedding_service.encode

    def counted_encode(texts, batch_size=32):
        inference_stats["calls"] += 1
        inference_stats["texts"] += len(texts)
        return original_encode(texts, batch_size=batch_size)

    embedding_service.encode = counted_encode

    original_cached = embedding_service.encode_cached_product_texts

    def tracked_cached_encode(texts, tenant_id, batch_size=32):
        keys = [
            embedding_service._product_cache_key(tenant_id.strip(), item)
            for item in texts
        ]
        unique_keys = set(keys)

        with embedding_service._product_cache_lock:
            existing_keys = set(
                embedding_service._product_embedding_cache.keys()
            )

        prior_hits = len(unique_keys & existing_keys)
        unique_texts = len(unique_keys)

        before_calls = inference_stats["calls"]
        before_texts = inference_stats["texts"]

        result = original_cached(
            texts,
            tenant_id=tenant_id,
            batch_size=batch_size,
        )

        customers_stats.append({
            "requested_texts": len(texts),
            "unique_texts": unique_texts,
            "already_cached_unique_texts": prior_hits,
            "inference_calls": inference_stats["calls"] - before_calls,
            "inference_texts": inference_stats["texts"] - before_texts,
        })

        return result

    embedding_service.encode_cached_product_texts = tracked_cached_encode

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

            print(f"Database: {identity[0]}")
            print(f"Role: {identity[1]}")
            print(f"Read-only: {identity[2]}")
            print(f"Tenant: {tenant.id}")

            for customer_id, expected_history in CUSTOMERS:
                customers_stats = []

                profile = builder.build(
                    db=db,
                    tenant_id=tenant.id,
                    customer_id=UUID(customer_id),
                )

                if profile is None:
                    raise RuntimeError(
                        f"Customer {customer_id} has no profile."
                    )

                if len(profile.interacted_product_ids) != expected_history:
                    raise RuntimeError(
                        f"Expected history {expected_history}, got "
                        f"{len(profile.interacted_product_ids)}."
                    )

                if len(customers_stats) != 1:
                    raise RuntimeError("Unexpected cache instrumentation count.")

                stats = customers_stats[0]
                stats["customer_id"] = customer_id
                stats["expected_history"] = expected_history
                stats["profile_embedding_shape"] = list(
                    profile.embedding.shape
                )

                report["customers"].append(stats)

                print(
                    f"History {expected_history:3}: "
                    f"requested={stats['requested_texts']:3}, "
                    f"unique={stats['unique_texts']:3}, "
                    f"prior_cache_hits={stats['already_cached_unique_texts']:3}, "
                    f"inference_texts={stats['inference_texts']:3}, "
                    f"inference_calls={stats['inference_calls']}"
                )

    report["total_inference_calls"] = inference_stats["calls"]
    report["total_inference_texts"] = inference_stats["texts"]
    report["final_cache_entries"] = len(
        embedding_service._product_embedding_cache
    )

    results_dir = ROOT / "benchmarks" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_path = results_dir / f"bamo_cross_customer_cache_{timestamp}.json"

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n========== TOTALS ==========")
    print("Inference calls:", inference_stats["calls"])
    print("Inference texts:", inference_stats["texts"])
    print("Cache entries:", report["final_cache_entries"])
    print("Report:", report_path)

finally:
    engine.dispose()
