import argparse
import asyncio
import json
import math
import random
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import httpx


def percentile(values, percent):
    ordered = sorted(values)
    index = max(0, math.ceil(percent / 100 * len(ordered)) - 1)
    return ordered[index]


def validate_response(response, tenant_id, expected_customer_id=None):
    if response.status_code != 200:
        return False

    try:
        payload = response.json()

        if not isinstance(payload, dict):
            return False

        if expected_customer_id is not None:
            if payload.get("customer_id") != expected_customer_id:
                return False

        items = payload.get("items")
        total = payload.get("total")

        if not isinstance(items, list) or not isinstance(total, int):
            return False

        if total != len(items) or len(items) != 10:
            return False

        return all(
            isinstance(item, dict)
            and isinstance(item.get("product"), dict)
            and str(item["product"].get("tenant_id")) == tenant_id
            and isinstance(item.get("score"), (int, float))
            and math.isfinite(item["score"])
            for item in items
        )

    except (ValueError, TypeError):
        return False


async def request_customer(client, base_url, api_key, customer_id):
    endpoint = (
        base_url.rstrip("/")
        + f"/api/v1/recommendations/personalized/{customer_id}"
    )

    return await client.get(
        endpoint,
        params={"limit": 10},
        headers={"X-API-Key": api_key},
    )


async def prewarm_customers(
    client,
    base_url,
    api_key,
    customers,
    tenant_id,
):
    print(f"Prewarming {len(customers)} distinct customers...")

    for index, customer in enumerate(customers, start=1):
        customer_id = customer["customer_id"]

        response = await request_customer(
            client,
            base_url,
            api_key,
            customer_id,
        )

        if not validate_response(response, tenant_id, customer_id):
            raise RuntimeError(
                f"Prewarm failed for customer {index}: "
                f"HTTP {response.status_code} or invalid response."
            )

    print("Customer prewarming passed.")


async def run_level(
    client,
    base_url,
    api_key,
    customers,
    tenant_id,
    concurrency,
    requests_count,
    seed,
):
    semaphore = asyncio.Semaphore(concurrency)
    rng = random.Random(seed)

    customer_ids = [
        rng.choice(customers)["customer_id"]
        for _ in range(requests_count)
    ]

    latencies = []
    statuses = Counter()
    errors = Counter()
    valid_responses = 0

    async def one_request(customer_id):
        nonlocal valid_responses

        async with semaphore:
            started = time.perf_counter()

            try:
                response = await request_customer(
                    client,
                    base_url,
                    api_key,
                    customer_id,
                )

                elapsed = (time.perf_counter() - started) * 1000
                latencies.append(elapsed)
                statuses[str(response.status_code)] += 1

                if validate_response(response, tenant_id, customer_id):
                    valid_responses += 1
                else:
                    errors["invalid_response_or_tenant"] += 1

            except Exception as exc:
                elapsed = (time.perf_counter() - started) * 1000
                latencies.append(elapsed)
                errors[type(exc).__name__] += 1

    started = time.perf_counter()

    await asyncio.gather(
        *(one_request(customer_id) for customer_id in customer_ids)
    )

    elapsed_seconds = time.perf_counter() - started

    attempted_requests = len(latencies)
    successful_requests = valid_responses

    return {
        "concurrency": concurrency,
        "requests_attempted": attempted_requests,
        "valid_responses": successful_requests,
        "failed_requests": attempted_requests - successful_requests,
        "distinct_customers_available": len(customers),
        "distinct_customers_requested": len(set(customer_ids)),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "attempted_throughput_requests_per_second": round(
            attempted_requests / elapsed_seconds, 2
        ),
        "successful_throughput_requests_per_second": round(
            successful_requests / elapsed_seconds, 2
        ),
        "latency_ms": {
            "median": round(statistics.median(latencies), 2),
            "p95": round(percentile(latencies, 95), 2),
            "p99": round(percentile(latencies, 99), 2),
            "min": round(min(latencies), 2),
            "max": round(max(latencies), 2),
            "mean": round(statistics.mean(latencies), 2),
        },
        "http_status_counts": dict(statuses),
        "errors": dict(errors),
    }


async def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=300)
    parser.add_argument("--concurrency", default="5,10,25")
    parser.add_argument(
        "--customers-file",
        default="benchmarks/data/personalized_customer_ids.json",
    )
    parser.add_argument(
        "--key-file",
        default=r"C:\bamo_backups\bamo_scale_performance_api_key.txt",
    )

    args = parser.parse_args()

    if args.requests <= 0:
        raise ValueError("Requests must be positive.")

    customers_data = json.loads(
        Path(args.customers_file).read_text(encoding="utf-8")
    )

    customers = customers_data["customers"]
    tenant_id = customers_data["tenant_id"]

    if len(customers) != 100:
        raise RuntimeError("Expected exactly 100 benchmark customers.")

    if len({item["customer_id"] for item in customers}) != 100:
        raise RuntimeError("Customer sample contains duplicate IDs.")

    if customers_data["database"] != "bamo_perf_test":
        raise RuntimeError("Customer sample is from an unexpected database.")

    if not tenant_id:
        raise RuntimeError("Benchmark tenant ID is missing.")

    api_key = Path(args.key_file).read_text(encoding="utf-8").strip()

    if not api_key:
        raise RuntimeError("API key file is empty.")

    levels = [
        int(value.strip())
        for value in args.concurrency.split(",")
    ]

    if not levels or any(level <= 0 for level in levels):
        raise ValueError("Invalid concurrency levels.")

    if len(set(levels)) != len(levels):
        raise ValueError("Concurrency levels must be unique.")

    limits = httpx.Limits(
        max_connections=max(100, max(levels)),
        max_keepalive_connections=max(50, max(levels)),
    )

    print("Base URL:", args.base_url)
    print("Tenant:", tenant_id)
    print("Customers:", len(customers))
    print("History groups:", customers_data["history_groups"])
    print("Concurrency levels:", levels)
    print("Requests per level:", args.requests)
    print("API key loaded privately.")

    results = []

    async with httpx.AsyncClient(
        timeout=60.0,
        limits=limits,
    ) as client:

        await prewarm_customers(
            client,
            args.base_url,
            api_key,
            customers,
            tenant_id,
        )

        for level in levels:
            print(f"\nRunning concurrency={level}...")

            result = await run_level(
                client=client,
                base_url=args.base_url,
                api_key=api_key,
                customers=customers,
                tenant_id=tenant_id,
                concurrency=level,
                requests_count=args.requests,
                seed=20261226 + level,
            )

            results.append(result)
            print(json.dumps(result, indent=2))

    report = {
        "benchmark": "bamo_personalized_varied_customer_concurrency",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "base_url": args.base_url,
        "endpoint": "/api/v1/recommendations/personalized/{customer_id}",
        "database": "bamo_perf_test",
        "tenant_id": tenant_id,
        "customer_count": len(customers),
        "history_groups": customers_data["history_groups"],
        "warmup_requests": len(customers),
        "requests_per_concurrency_level": args.requests,
        "concurrency_levels": levels,
        "results": results,
    }

    output_dir = Path("benchmarks/results")
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    port = args.base_url.rstrip("/").split(":")[-1]

    output_path = output_dir / (
        f"bamo_personalized_varied_c{port}_{timestamp}.json"
    )

    output_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nReport saved:", output_path)


if __name__ == "__main__":
    asyncio.run(main())
