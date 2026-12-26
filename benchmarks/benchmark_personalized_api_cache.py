from __future__ import annotations

import json
import math
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from dataclasses import replace
from urllib.parse import urlsplit, urlunsplit

from dotenv import dotenv_values
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, delete
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bamo.api.v1 import recommendations as recommendations_api
from bamo.authentication.api_keys import create_api_key
from bamo.caching.metrics import CacheMetrics
from bamo.config import get_settings
from bamo.database.models.api_key import APIKey
from bamo.database.models.customer import Customer
from bamo.database.models.tenant import Tenant
from bamo.database.session import get_db
from bamo.main import app
from bamo.ml.workers.runtime import get_tenant_index_builder
from bamo.recommendation.service import get_recommendation_service


TENANT_ID = "f3f50c7a-b327-5bfe-b60b-f32f09f6aa11"
CUSTOMER_ID = "803b45cf-2567-5709-a495-27c6d54f0de6"
ENDPOINT = f"/api/v1/recommendations/personalized/{CUSTOMER_ID}"

INDEX_STORAGE = (
    ROOT
    / "benchmarks"
    / "tenant_index_storage"
)

EXPECTED_GENERATION = "698cc41319d44cb8b2ddb5e4a90bc283"


class FakeRedis:
    """Minimal Redis substitute for response-cache benchmarking."""

    def __init__(self):
        self.data = {}
        self.get_calls = 0
        self.set_calls = 0

    def get(self, key):
        self.get_calls += 1
        return self.data.get(key)

    def set(self, key, value, ex=None):
        self.set_calls += 1
        self.data[key] = value
        return True

    def clear(self):
        self.data.clear()


def percentile(values, fraction):
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def summarize(samples):
    return {
        "requests": len(samples),
        "median_ms": round(statistics.median(samples), 3),
        "p95_ms": round(percentile(samples, 0.95), 3),
        "min_ms": round(min(samples), 3),
        "max_ms": round(max(samples), 3),
        "mean_ms": round(statistics.mean(samples), 3),
    }


def benchmark_requests(client, api_key, name, warmups, iterations):
    headers = {"X-API-Key": api_key}

    for _ in range(warmups):
        response = client.get(ENDPOINT, headers=headers)

        if response.status_code != 200:
            raise RuntimeError(
                f"{name} warmup failed: HTTP {response.status_code}: "
                f"{response.text[:1000]}"
            )

    samples = []

    for _ in range(iterations):
        start = time.perf_counter_ns()

        response = client.get(ENDPOINT, headers=headers)

        elapsed = time.perf_counter_ns() - start

        if response.status_code != 200:
            raise RuntimeError(
                f"{name} failed: HTTP {response.status_code}: "
                f"{response.text[:1000]}"
            )

        payload = response.json()

        if payload.get("customer_id") != CUSTOMER_ID:
            raise RuntimeError(f"{name}: unexpected customer in response.")

        if not isinstance(payload.get("items"), list):
            raise RuntimeError(f"{name}: response items are not a list.")

        if not isinstance(payload.get("total"), int):
            raise RuntimeError(f"{name}: response total is not an integer.")

        samples.append(elapsed / 1_000_000)

    return summarize(samples)


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Benchmark personalized BAMO API response and embedding caches."
    )
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    args = parser.parse_args()

    if args.warmups < 0 or args.iterations < 3:
        parser.error("Warmups must be >= 0 and iterations must be >= 3.")

    env = dotenv_values(ROOT / ".env")
    migration_url = env.get("BAMO_MIGRATION_DATABASE_URL")

    if not migration_url:
        raise RuntimeError(
            "BAMO_MIGRATION_DATABASE_URL must be present in .env."
        )

    parsed = make_url(migration_url)

    if parsed.username != "bamo_migrator":
        raise RuntimeError("Refusing benchmark: URL is not bamo_migrator.")

    if parsed.host not in {"localhost", "127.0.0.1"}:
        raise RuntimeError("Refusing benchmark: DB host is not local.")

    if parsed.database != "bamo_security_test":
        raise RuntimeError(
            "Refusing benchmark: expected the configured migration URL "
            "to reference bamo_security_test."
        )

    benchmark_url = parsed.set(
        drivername="postgresql+psycopg",
        database="bamo_perf_test",
    )

    if (
        benchmark_url.database != "bamo_perf_test"
        or benchmark_url.username != "bamo_migrator"
        or benchmark_url.host not in {"localhost", "127.0.0.1"}
    ):
        raise RuntimeError("Benchmark database safety check failed.")

    index_dir = (
        INDEX_STORAGE
        / TENANT_ID
        / EXPECTED_GENERATION
    )

    manifest_path = INDEX_STORAGE / TENANT_ID / "manifest.json"

    if not index_dir.is_dir():
        raise RuntimeError(
            f"Isolated benchmark index generation not found: {index_dir}"
        )

    if not manifest_path.is_file():
        raise RuntimeError(
            f"Isolated benchmark index manifest not found: {manifest_path}"
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if manifest.get("tenant_id") != TENANT_ID:
        raise RuntimeError("Benchmark index manifest tenant mismatch.")

    if manifest.get("generation") != EXPECTED_GENERATION:
        raise RuntimeError("Benchmark index generation mismatch.")

    engine = create_engine(
        benchmark_url,
        pool_pre_ping=True,
        hide_parameters=True,
    )

    SessionLocal = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    key_record_id = None
    raw_api_key = None
    client = None

    previous_overrides = dict(app.dependency_overrides)
    previous_state = {
        "settings": getattr(app.state, "settings", None),
        "redis_client": getattr(app.state, "redis_client", None),
        "rate_limiter": getattr(app.state, "rate_limiter", None),
        "cache_metrics": getattr(app.state, "cache_metrics", None),
    }

    previous_storage = os.environ.get("BAMO_INDEX_STORAGE_DIR")

    try:
        # Confirm the benchmark tenant/customer exist only in perf DB.
        with SessionLocal() as db:
            tenant = db.get(Tenant, TENANT_ID)
            customer = db.get(Customer, CUSTOMER_ID)

            if tenant is None or customer is None:
                raise RuntimeError(
                    "Benchmark tenant or customer is missing from bamo_perf_test."
                )

            if str(customer.tenant_id) != TENANT_ID:
                raise RuntimeError("Benchmark customer tenant mismatch.")

            key_record, raw_api_key = create_api_key(
                tenant_id=tenant.id,
                name="Personalized API Performance Benchmark",
            )
            db.add(key_record)
            db.commit()
            key_record_id = key_record.id

        # Force the runtime index builder to use isolated benchmark storage.
        os.environ["BAMO_INDEX_STORAGE_DIR"] = str(INDEX_STORAGE)
        get_tenant_index_builder.cache_clear()

        # Initialize the actual BAMO recommendation service.
        recommendation_service = get_recommendation_service()

        # Benchmark-only instrumentation at the model inference boundary.
        embedding_service = (
            recommendation_service
            .candidate_generation_service
            .personalized_source
            .profile_builder
            .embedding_service
        )
        original_encode = embedding_service.encode

        inference_stats = {
            "calls": 0,
            "texts": 0,
        }

        def counted_encode(texts, batch_size=32):
            inference_stats["calls"] += 1
            inference_stats["texts"] += len(texts)
            return original_encode(
                texts,
                batch_size=batch_size,
            )

        embedding_service.encode = counted_encode

        def embedding_checkpoint():
            return {
                "inference_calls": inference_stats["calls"],
                "inference_texts": inference_stats["texts"],
                "cache_entries": len(
                    embedding_service._product_embedding_cache
                ),
            }

        fake_redis = FakeRedis()

        def override_get_db():
            with SessionLocal() as session:
                yield session

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[
            recommendations_api.get_recommendation_service
        ] = lambda: recommendation_service

        app.state.settings = replace(
            get_settings(),
            app_env="test",
            rate_limit_enabled=False,
        )
        app.state.redis_client = fake_redis
        app.state.rate_limiter = None
        app.state.cache_metrics = CacheMetrics()

        # Skip application lifespan to avoid opening production resources.
        client = TestClient(app)

        print("\n========== PERSONALIZED API CACHE BENCHMARK ==========")
        print(f"Database:          {benchmark_url.database}")
        print(f"DB role:           {benchmark_url.username}")
        print(f"DB host:           {benchmark_url.host}")
        print(f"Tenant:            {TENANT_ID}")
        print(f"Customer:          {CUSTOMER_ID}")
        print(f"Index storage:     {INDEX_STORAGE}")
        print(f"Warmups:           {args.warmups}")
        print(f"Measured requests: {args.iterations}")
        print("API route:         real FastAPI personalized endpoint")
        print("Authentication:    real BAMO API-key authentication")
        print("Redis:             in-memory fake")
        print("Recommendation:    real BAMO recommendation service")

        # Cold personalized request: no response cache, embedding cache
        # is initially empty for this newly created service.
        fake_redis.clear()

        cold_start = time.perf_counter()

        response = client.get(
            ENDPOINT,
            headers={"X-API-Key": raw_api_key},
        )

        cold_elapsed_ms = (
            time.perf_counter() - cold_start
        ) * 1000

        if response.status_code != 200:
            raise RuntimeError(
                "Cold personalized request failed: "
                f"HTTP {response.status_code}: {response.text[:1000]}"
            )

        cold_payload = response.json()

        if not isinstance(cold_payload.get("items"), list):
            raise RuntimeError("Cold request returned invalid response schema.")

        embedding_checkpoints = {
            "after_cold_request": embedding_checkpoint(),
        }

        print(f"\nCold first request: {cold_elapsed_ms:.3f} ms")
        print(f"Cold result count:  {cold_payload['total']}")

        # Prime the response cache, then measure true cache hits.
        results = {}

        results["warm_response_cache_hit"] = benchmark_requests(
            client,
            raw_api_key,
            "response_cache_hit",
            args.warmups,
            args.iterations,
        )

        embedding_checkpoints["after_response_cache_hits"] = (
            embedding_checkpoint()
        )

        # Clear only response cache. The embedding service and its product
        # embedding cache stay alive. Each measured request should therefore
        # recompute the personalized response without repeating product-text
        # embedding inference for cached texts.
        def clear_response_cache():
            fake_redis.clear()

        headers = {"X-API-Key": raw_api_key}

        for _ in range(args.warmups):
            fake_redis.clear()
            response = client.get(ENDPOINT, headers=headers)

            if response.status_code != 200:
                raise RuntimeError(
                    "Warm embedding-cache warmup failed: "
                    f"HTTP {response.status_code}: {response.text[:1000]}"
                )

        embedding_checkpoints["after_embedding_cache_warmups"] = (
            embedding_checkpoint()
        )

        samples = []

        for _ in range(args.iterations):
            fake_redis.clear()

            start = time.perf_counter_ns()
            response = client.get(ENDPOINT, headers=headers)
            elapsed = time.perf_counter_ns() - start

            if response.status_code != 200:
                raise RuntimeError(
                    "Embedding-cache warm request failed: "
                    f"HTTP {response.status_code}: {response.text[:1000]}"
                )

            payload = response.json()

            if not isinstance(payload.get("items"), list):
                raise RuntimeError(
                    "Embedding-cache warm request returned invalid schema."
                )

            samples.append(elapsed / 1_000_000)

        results["response_cache_miss_embedding_cache_warm"] = summarize(
            samples
        )

        embedding_checkpoints["after_measured_embedding_cache_requests"] = (
            embedding_checkpoint()
        )

        timestamp = datetime.now(timezone.utc)

        report = {
            "benchmark": {
                "name": "BAMO Personalized API Cache Benchmark",
                "timestamp_utc": timestamp.isoformat(),
                "warmups": args.warmups,
                "iterations": args.iterations,
                "endpoint": ENDPOINT,
            },
            "environment": {
                "python": sys.version,
                "platform": platform.platform(),
                "processor": platform.processor(),
                "cpu_count": os.cpu_count(),
                "database": "bamo_perf_test",
                "database_role": "bamo_migrator",
                "database_host": benchmark_url.host,
                "redis": "FakeRedis",
                "recommendation_service": "Real BAMO RecommendationService",
                "index_storage": str(INDEX_STORAGE),
                "index_generation": EXPECTED_GENERATION,
            },
            "cold_first_request_ms": round(cold_elapsed_ms, 3),
            "cold_response_total": cold_payload["total"],
            "embedding_cache_instrumentation": embedding_checkpoints,
            "results": results,
            "validation": {
                "database_identity_verified": True,
                "tenant_customer_ownership_verified": True,
                "isolated_index_manifest_verified": True,
                "real_api_key_authentication_used": True,
                "real_personalized_endpoint_used": True,
                "response_schema_validated": True,
            },
            "limitations": [
                "Redis is simulated; real Redis network latency is not measured.",
                "Single-client benchmark; no concurrent load testing.",
                "First request includes model initialization if not already initialized.",
                "Only the isolated performance database and index storage are used.",
            ],
        }

        output_dir = ROOT / "benchmarks" / "results"
        output_dir.mkdir(parents=True, exist_ok=True)

        report_path = output_dir / (
            "bamo_personalized_api_cache_"
            + timestamp.strftime("%Y%m%dT%H%M%SZ")
            + ".json"
        )

        report_path.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

        print("\n========== RESULTS ==========")

        for name, metrics in results.items():
            print(f"\n{name}")
            print(f"  Median: {metrics['median_ms']:.3f} ms")
            print(f"  P95:    {metrics['p95_ms']:.3f} ms")
            print(f"  Min:    {metrics['min_ms']:.3f} ms")
            print(f"  Max:    {metrics['max_ms']:.3f} ms")

        print("\n========== REPORT ==========")
        print(report_path)

    finally:
        if (
            "embedding_service" in locals()
            and "original_encode" in locals()
        ):
            embedding_service.encode = original_encode

        if client is not None:
            client.close()

        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous_overrides)

        for name, value in previous_state.items():
            if value is None:
                if hasattr(app.state, name):
                    delattr(app.state, name)
            else:
                setattr(app.state, name, value)

        if previous_storage is None:
            os.environ.pop("BAMO_INDEX_STORAGE_DIR", None)
        else:
            os.environ["BAMO_INDEX_STORAGE_DIR"] = previous_storage

        get_tenant_index_builder.cache_clear()

        if key_record_id is not None:
            try:
                with SessionLocal() as db:
                    db.execute(
                        delete(APIKey).where(APIKey.id == key_record_id)
                    )
                    db.commit()
                print("\nBenchmark API key cleanup: PASS")
            except Exception as exc:
                print(
                    "\nWARNING: benchmark API key cleanup failed. "
                    f"Exception type: {type(exc).__name__}"
                )

        engine.dispose()


if __name__ == "__main__":
    main()
