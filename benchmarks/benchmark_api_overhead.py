from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from bamo.config import get_settings
from dataclasses import replace
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


from bamo.api.v1 import recommendations as recommendations_api
from bamo.authentication.api_keys import create_api_key
from bamo.database.base import Base
from bamo.database.models.customer import Customer
from bamo.database.models.product import Product
from bamo.database.models.tenant import Tenant
from bamo.database.session import get_db
from bamo.main import app


ENDPOINT = "/api/v1/recommendations/orchestrate"
SCRIPT_VERSION = "1.0.0"


class FakeRedis:
    """In-memory Redis substitute for isolated API benchmarking."""

    def __init__(self):
        self.data: dict[str, str] = {}
        self.get_calls = 0
        self.set_calls = 0

    def get(self, key: str):
        self.get_calls += 1
        return self.data.get(key)

    def set(self, key: str, value: str, ex=None):
        self.set_calls += 1
        self.data[key] = value
        return True


class FakeRecommendationService:
    """
    Measures endpoint and dispatch overhead without model inference,
    FAISS, or real candidate generation.
    """

    def __init__(self):
        self.calls = {
            "semantic_search": 0,
            "similar_products": 0,
            "personalized": 0,
            "trending": 0,
            "frequently_bought_together": 0,
            "cold_start": 0,
        }
        self.orchestration_calls = 0

    def _retrieve(self, strategy: str, **kwargs):
        self.calls[strategy] += 1
        return []

    def retrieve_candidates_with_metadata(self, **kwargs):
        return self._retrieve("semantic_search", **kwargs)

    def retrieve_similar_products_with_metadata(self, **kwargs):
        return self._retrieve("similar_products", **kwargs)

    def retrieve_personalized_products_with_metadata(self, **kwargs):
        return self._retrieve("personalized", **kwargs)

    def retrieve_trending_products_with_metadata(self, **kwargs):
        return self._retrieve("trending", **kwargs)

    def retrieve_frequently_bought_together_with_metadata(self, **kwargs):
        return self._retrieve("frequently_bought_together", **kwargs)

    def retrieve_cold_start_products_with_metadata(self, **kwargs):
        return self._retrieve("cold_start", **kwargs)

    def orchestrate_candidates(self, candidates, context):
        self.orchestration_calls += 1
        return SimpleNamespace(
            recommendations=(),
            total_excluded=0,
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark BAMO recommendation API overhead."
    )

    parser.add_argument(
        "--warmups",
        type=int,
        default=10,
        help="Warmup requests per scenario.",
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=100,
        help="Measured requests per scenario.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "benchmarks" / "results",
        help="Directory for JSON benchmark reports.",
    )

    args = parser.parse_args()

    if args.warmups < 0:
        parser.error("--warmups must be zero or greater.")

    if args.iterations < 10:
        parser.error("--iterations must be at least 10.")

    return args


def percentile(values: list[float], percentile_value: float) -> float:
    """Nearest-rank percentile."""
    ordered = sorted(values)
    index = max(
        0,
        math.ceil(percentile_value * len(ordered)) - 1,
    )
    return ordered[index]


def summarize_latency(samples_ms: list[float], elapsed_seconds: float):
    return {
        "requests": len(samples_ms),
        "median_ms": round(statistics.median(samples_ms), 3),
        "p95_ms": round(percentile(samples_ms, 0.95), 3),
        "min_ms": round(min(samples_ms), 3),
        "max_ms": round(max(samples_ms), 3),
        "mean_ms": round(statistics.mean(samples_ms), 3),
        "throughput_requests_per_second": round(
            len(samples_ms) / elapsed_seconds,
            2,
        ),
        "elapsed_seconds": round(elapsed_seconds, 3),
    }


def create_test_data(SessionLocal):
    with SessionLocal() as db:
        tenant = Tenant(
            name="BAMO API Benchmark Tenant",
            slug=f"benchmark-{uuid4().hex[:12]}",
        )
        db.add(tenant)
        db.flush()

        api_key_record, raw_api_key = create_api_key(
            tenant_id=tenant.id,
            name="Local Benchmark API Key",
        )
        db.add(api_key_record)

        product = Product(
            tenant_id=tenant.id,
            external_id=str(uuid4()),
            title="Benchmark Product",
            description="Synthetic product used for local API benchmarking.",
            category="electronics",
            subcategory="accessories",
            price=Decimal("100.00"),
            currency="ETB",
            stock=10,
            is_active=True,
        )
        db.add(product)

        customer = Customer(
            tenant_id=tenant.id,
            external_id=str(uuid4()),
            email=f"{uuid4().hex}@example.com",
            display_name="Benchmark Customer",
            is_active=True,
        )
        db.add(customer)

        db.commit()

        return {
            "api_key": raw_api_key,
            "product_id": str(product.id),
            "customer_id": str(customer.id),
        }


def validate_response(response, scenario_name: str):
    if response.status_code != 200:
        raise RuntimeError(
            f"{scenario_name}: expected HTTP 200, "
            f"received {response.status_code}. "
            f"Response: {response.text[:1000]}"
        )

    try:
        payload = response.json()
    except ValueError as exc:
        raise RuntimeError(
            f"{scenario_name}: endpoint returned invalid JSON."
        ) from exc

    required_fields = {"items", "total", "total_excluded"}

    if not required_fields.issubset(payload):
        raise RuntimeError(
            f"{scenario_name}: unexpected response schema: "
            f"{list(payload.keys())}"
        )

    if not isinstance(payload["items"], list):
        raise RuntimeError(
            f"{scenario_name}: response items must be a list."
        )

    return payload


def post_request(client, api_key: str, payload: dict, scenario_name: str):
    response = client.post(
        ENDPOINT,
        json=payload,
        headers={"X-API-Key": api_key},
    )

    return validate_response(response, scenario_name)


def benchmark_scenario(
    *,
    name: str,
    client,
    api_key: str,
    payload: dict,
    warmups: int,
    iterations: int,
    before_each=None,
    before_measurement=None,
):
    if before_measurement is not None:
        before_measurement()

    for _ in range(warmups):
        if before_each is not None:
            before_each()

        post_request(
            client,
            api_key,
            payload,
            name,
        )

    samples_ms = []
    total_start = time.perf_counter()

    for _ in range(iterations):
        if before_each is not None:
            before_each()

        request_start = time.perf_counter_ns()

        post_request(
            client,
            api_key,
            payload,
            name,
        )

        request_end = time.perf_counter_ns()

        samples_ms.append(
            (request_end - request_start) / 1_000_000
        )

    elapsed_seconds = time.perf_counter() - total_start

    return summarize_latency(
        samples_ms,
        elapsed_seconds,
    )


def main():
    args = parse_args()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(bind=engine)

    SessionLocal = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    previous_overrides = dict(app.dependency_overrides)
    previous_redis_client = getattr(
        app.state,
        "redis_client",
        None,
    )

    client = None

    try:
        test_data = create_test_data(SessionLocal)

        fake_service = FakeRecommendationService()
        fake_redis = FakeRedis()

        def override_get_db():
            with SessionLocal() as session:
                yield session

        app.dependency_overrides[get_db] = override_get_db

        app.dependency_overrides[
            recommendations_api.get_recommendation_service
        ] = lambda: fake_service

        # The real lifespan is intentionally skipped in this benchmark.
        # Initialize only the application state required by middleware.
        benchmark_settings = replace(
            get_settings(),
            app_env="test",
            rate_limit_enabled=False,
        )
        app.state.settings = benchmark_settings
        app.state.rate_limiter = None

        client = TestClient(app)
        client.app.state.redis_client = fake_redis

        headers_api_key = test_data["api_key"]

        trending_payload = {
            "strategies": ["trending"],
            "limit": 5,
            "candidate_limit": 20,
        }

        one_strategy_payload = {
            "strategies": ["trending"],
            "limit": 5,
            "candidate_limit": 20,
        }

        six_strategy_payload = {
            "strategies": [
                "semantic_search",
                "similar_products",
                "personalized",
                "trending",
                "frequently_bought_together",
                "cold_start",
            ],
            "query": "benchmark search query",
            "product_id": test_data["product_id"],
            "customer_id": test_data["customer_id"],
            "limit": 10,
            "candidate_limit": 50,
            "min_support": 2,
        }

        results = {}

        print("\n========== BAMO API OVERHEAD BENCHMARK ==========")
        print(f"Warmups per scenario: {args.warmups}")
        print(f"Measured requests:    {args.iterations}")
        print("Database:             isolated in-memory SQLite")
        print("Redis:                in-memory fake")
        print("Recommendation engine: fake, empty candidate results")

        # Scenario 1: cache hit.
        client.app.state.redis_client = fake_redis
        fake_redis.data.clear()

        post_request(
            client,
            headers_api_key,
            trending_payload,
            "cache_hit_prime",
        )

        results["cache_hit"] = benchmark_scenario(
            name="cache_hit",
            client=client,
            api_key=headers_api_key,
            payload=trending_payload,
            warmups=args.warmups,
            iterations=args.iterations,
        )

        # Confirm the scenario really used cached data.
        if fake_service.calls["trending"] != 1:
            raise RuntimeError(
                "Cache-hit validation failed: "
                "recommendation generation was unexpectedly repeated."
            )

        # Scenario 2: cache miss.
        client.app.state.redis_client = fake_redis

        def clear_cache():
            fake_redis.data.clear()

        results["cache_miss"] = benchmark_scenario(
            name="cache_miss",
            client=client,
            api_key=headers_api_key,
            payload=trending_payload,
            warmups=args.warmups,
            iterations=args.iterations,
            before_each=clear_cache,
        )

        # Scenario 3: cache disabled.
        client.app.state.redis_client = None

        results["cache_disabled"] = benchmark_scenario(
            name="cache_disabled",
            client=client,
            api_key=headers_api_key,
            payload=trending_payload,
            warmups=args.warmups,
            iterations=args.iterations,
        )

        # Scenario 4: one strategy, cache disabled.
        client.app.state.redis_client = None

        results["orchestration_one_strategy"] = benchmark_scenario(
            name="orchestration_one_strategy",
            client=client,
            api_key=headers_api_key,
            payload=one_strategy_payload,
            warmups=args.warmups,
            iterations=args.iterations,
        )

        # Scenario 5: all six strategies, cache disabled.
        client.app.state.redis_client = None

        results["orchestration_six_strategies"] = benchmark_scenario(
            name="orchestration_six_strategies",
            client=client,
            api_key=headers_api_key,
            payload=six_strategy_payload,
            warmups=args.warmups,
            iterations=args.iterations,
        )

        # Verify that all six strategy dispatch paths were exercised.
        expected_strategies = {
            "semantic_search",
            "similar_products",
            "personalized",
            "trending",
            "frequently_bought_together",
            "cold_start",
        }

        if not expected_strategies.issubset(fake_service.calls):
            raise RuntimeError(
                "Not all recommendation strategies were registered."
            )

        if any(fake_service.calls[name] == 0 for name in expected_strategies):
            raise RuntimeError(
                "At least one strategy was not executed."
            )

        timestamp = datetime.now(timezone.utc)

        report = {
            "benchmark": {
                "name": "BAMO Recommendation API Overhead",
                "script_version": SCRIPT_VERSION,
                "timestamp_utc": timestamp.isoformat(),
                "warmups_per_scenario": args.warmups,
                "iterations_per_scenario": args.iterations,
            },
            "environment": {
                "python": sys.version,
                "platform": platform.platform(),
                "processor": platform.processor(),
                "cpu_count": os.cpu_count(),
                "database": "SQLite in-memory StaticPool",
                "redis": "FakeRedis in-memory implementation",
                "recommendation_service": "FakeRecommendationService",
            },
            "results": results,
            "validation": {
                "all_http_responses_successful": True,
                "response_schema_validated": True,
                "cache_hit_verified": True,
                "six_strategy_dispatch_verified": True,
                "strategy_call_counts": fake_service.calls,
                "orchestration_call_count": (
                    fake_service.orchestration_calls
                ),
                "fake_redis_get_calls": fake_redis.get_calls,
                "fake_redis_set_calls": fake_redis.set_calls,
            },
            "limitations": [
                "Does not measure PostgreSQL performance.",
                "Does not measure real Redis network or serialization latency.",
                "Does not measure MiniLM inference or FAISS search.",
                "Candidate generation returns empty lists.",
                "Does not measure concurrent load or production capacity.",
                "Results represent local API overhead only.",
            ],
        }

        filename = (
            "bamo_api_overhead_"
            + timestamp.strftime("%Y%m%dT%H%M%SZ")
            + ".json"
        )

        report_path = output_dir / filename

        report_path.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

        print("\n========== RESULTS ==========")

        for scenario, metrics in results.items():
            print(f"\n{scenario}")
            print(f"  Median:     {metrics['median_ms']:.3f} ms")
            print(f"  P95:        {metrics['p95_ms']:.3f} ms")
            print(
                "  Throughput: "
                f"{metrics['throughput_requests_per_second']:.2f} req/s"
            )

        print("\n========== VALIDATION ==========")
        print("HTTP response validation: PASS")
        print("Cache-hit validation:     PASS")
        print("Six-strategy dispatch:    PASS")
        print(f"Report: {report_path}")

    finally:
        if client is not None:
            client.close()

        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous_overrides)

        if previous_redis_client is None:
            if hasattr(app.state, "redis_client"):
                delattr(app.state, "redis_client")
        else:
            app.state.redis_client = previous_redis_client

        Base.metadata.drop_all(bind=engine)
        engine.dispose()


if __name__ == "__main__":
    main()
