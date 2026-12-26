
import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

import httpx


URL = "http://127.0.0.1:8000/_diagnostics/db-pool"
INTERVAL_SECONDS = 0.1
DURATION_SECONDS = 45


async def main():
    samples = []
    errors = []

    deadline = asyncio.get_running_loop().time() + DURATION_SECONDS

    async with httpx.AsyncClient(timeout=5.0) as client:
        while asyncio.get_running_loop().time() < deadline:
            timestamp = datetime.now(timezone.utc).isoformat()

            try:
                response = await client.get(URL)
                response.raise_for_status()

                pool = response.json()["database_pool"]

                samples.append({
                    "timestamp_utc": timestamp,
                    "pool_size": pool["pool_size"],
                    "checked_out": pool["checked_out"],
                    "overflow": pool["overflow"],
                    "checked_in": pool["checked_in"],
                })

            except Exception as exc:
                errors.append({
                    "timestamp_utc": timestamp,
                    "error_type": type(exc).__name__,
                })

            await asyncio.sleep(INTERVAL_SECONDS)

    if not samples:
        raise RuntimeError("No database pool samples were collected.")

    checked_out = [sample["checked_out"] for sample in samples]
    overflow = [sample["overflow"] for sample in samples]
    checked_in = [sample["checked_in"] for sample in samples]

    report = {
        "monitor": "bamo_live_database_pool",
        "started_at_utc": samples[0]["timestamp_utc"],
        "finished_at_utc": samples[-1]["timestamp_utc"],
        "duration_seconds": DURATION_SECONDS,
        "interval_seconds": INTERVAL_SECONDS,
        "samples": len(samples),
        "errors": len(errors),
        "pool_size": samples[0]["pool_size"],
        "peak_checked_out": max(checked_out),
        "average_checked_out": round(
            sum(checked_out) / len(checked_out), 2
        ),
        "peak_overflow": max(overflow),
        "minimum_checked_in": min(checked_in),
        "samples_at_normal_pool_capacity": sum(
            value >= samples[0]["pool_size"]
            for value in checked_out
        ),
        "sample_details": samples,
        "monitor_errors": errors,
    }

    output_dir = Path("benchmarks/results")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_dir
        / f"bamo_db_pool_monitor_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    )

    output_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(json.dumps({
        key: value
        for key, value in report.items()
        if key not in {"sample_details", "monitor_errors"}
    }, indent=2))

    print(f"\nReport: {output_path}")


if __name__ == "__main__":
    asyncio.run(main())
