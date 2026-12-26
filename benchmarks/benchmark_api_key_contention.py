import argparse
import asyncio
import json
import math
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


async def run_level(
    client,
    endpoint,
    api_keys,
    mode,
    concurrency,
    requests_count,
):
    semaphore = asyncio.Semaphore(concurrency)
    latencies = []
    statuses = Counter()
    errors = Counter()
    valid_responses = 0

    async def one_request(request_number):
        nonlocal valid_responses

        api_key = api_keys[request_number % len(api_keys)]

        async with semaphore:
            start = time.perf_counter()

            try:
                response = await client.get(
                    endpoint,
                    headers={"X-API-Key": api_key},
                )

                elapsed_ms = (time.perf_counter() - start) * 1000
                latencies.append(elapsed_ms)
                statuses[str(response.status_code)] += 1

                if response.status_code != 200:
                    errors[f"http_{response.status_code}"] += 1
                    return

                try:
                    payload = response.json()
                    valid = (
                        isinstance(payload, dict)
                        and isinstance(payload.get("total"), int)
                        and isinstance(payload.get("items"), list)
                        and payload["total"] == len(payload["items"])
                        and len(payload["items"]) == 10
                    )

                    if valid:
                        valid_responses += 1
                    else:
                        errors["invalid_response_schema_or_count"] += 1

                except Exception:
                    errors["invalid_json"] += 1

            except Exception as exc:
                elapsed_ms = (time.perf_counter() - start) * 1000
                latencies.append(elapsed_ms)
                errors[type(exc).__name__] += 1

    start = time.perf_counter()

    await asyncio.gather(
        *(one_request(i) for i in range(requests_count))
    )

    elapsed_seconds = time.perf_counter() - start

    return {
        "mode": mode,
        "concurrency": concurrency,
        "requests": requests_count,
        "elapsed_seconds": round(elapsed_seconds, 3),
        "throughput_requests_per_second": round(
            requests_count / elapsed_seconds, 2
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
        "valid_responses": valid_responses,
        "errors": dict(errors),
    }


async def warm_up(client, endpoint, api_keys, label):
    print(f"Warm-up: {label}")

    for api_key in api_keys:
        for _ in range(5):
            response = await client.get(
                endpoint,
                headers={"X-API-Key": api_key},
            )

            if response.status_code != 200:
                raise RuntimeError(
                    f"Warm-up failed with HTTP {response.status_code}."
                )

    print(f"Warm-up passed: {label}")


async def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
    )
    parser.add_argument(
        "--requests",
        type=int,
        default=500,
    )
    parser.add_argument(
        "--concurrency",
        default="1,5,10,25",
    )
    parser.add_argument(
        "--key-files",
        nargs="+",
        default=[
            r"C:\bamo_backups\bamo_api_load_key.txt",
            r"C:\bamo_backups\bamo_api_load_key_2.txt",
            r"C:\bamo_backups\bamo_api_load_key_3.txt",
            r"C:\bamo_backups\bamo_api_load_key_4.txt",
            r"C:\bamo_backups\bamo_api_load_key_5.txt",
        ],
    )

    args = parser.parse_args()

    if args.requests <= 0:
        parser.error("--requests must be positive.")

    concurrency_levels = [
        int(value.strip())
        for value in args.concurrency.split(",")
    ]

    if not concurrency_levels or any(
        value <= 0 for value in concurrency_levels
    ):
        parser.error("Concurrency levels must be positive integers.")

    if len(args.key_files) != 5:
        parser.error("Exactly five API-key files are required.")

    key_paths = [Path(path) for path in args.key_files]

    for path in key_paths:
        if not path.is_file():
            raise FileNotFoundError(
                f"Required private API-key file is missing: {path.name}"
            )

    api_keys = [
        path.read_text(encoding="utf-8").strip()
        for path in key_paths
    ]

    if any(not key for key in api_keys):
        raise RuntimeError("An API-key file is empty.")

    if len(set(api_keys)) != 5:
        raise RuntimeError("The five API-key files do not contain distinct keys.")

    endpoint = (
        args.base_url.rstrip("/")
        + "/api/v1/recommendations/cold-start?limit=10"
    )

    shared_key = [api_keys[0]]
    distributed_keys = api_keys

    results = []

    async with httpx.AsyncClient(timeout=30.0) as client:
        print("Endpoint:", endpoint)
        print("Requests per mode and concurrency:", args.requests)
        print("Concurrency levels:", concurrency_levels)
        print("API keys loaded: 5 (values not displayed)")

        await warm_up(
            client,
            endpoint,
            shared_key,
            "shared-key mode",
        )

        await warm_up(
            client,
            endpoint,
            distributed_keys,
            "five-key mode",
        )

        for index, concurrency in enumerate(concurrency_levels):
            modes = [
                ("shared_key", shared_key),
                ("five_keys", distributed_keys),
            ]

            # Alternate test order to reduce systematic ordering bias.
            if index % 2 == 1:
                modes.reverse()

            for mode, keys in modes:
                print(
                    f"Running mode={mode}, "
                    f"concurrency={concurrency} ..."
                )

                result = await run_level(
                    client=client,
                    endpoint=endpoint,
                    api_keys=keys,
                    mode=mode,
                    concurrency=concurrency,
                    requests_count=args.requests,
                )

                results.append(result)
                print(json.dumps(result, indent=2))

    report = {
        "benchmark": "bamo_api_key_contention_comparison",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": "/api/v1/recommendations/cold-start?limit=10",
        "requests_per_mode_per_concurrency": args.requests,
        "concurrency_levels": concurrency_levels,
        "modes": {
            "shared_key": "All requests use the original API key.",
            "five_keys": "Requests rotate across five API keys for the same tenant.",
        },
        "warmup": "Five requests per key in each mode.",
        "environment": (
            "Isolated PostgreSQL performance DB; "
            "real FastAPI; localhost"
        ),
        "results": results,
    }

    output_dir = Path("benchmarks/results")
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_path = (
        output_dir
        / f"bamo_api_key_contention_{timestamp}.json"
    )

    output_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nComparison benchmark completed.")
    print("Report saved:", output_path)


if __name__ == "__main__":
    asyncio.run(main())
