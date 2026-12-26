import asyncio
import time
from datetime import datetime, timezone

import httpx


URL = "http://127.0.0.1:8000/_diagnostics/threadpool"
INTERVAL_SECONDS = 0.1
DURATION_SECONDS = 45


async def main():
    samples = []
    deadline = time.monotonic() + DURATION_SECONDS

    async with httpx.AsyncClient(timeout=2.0) as client:
        while time.monotonic() < deadline:
            try:
                response = await client.get(URL)
                response.raise_for_status()

                pool = response.json()["thread_pool"]
                samples.append(pool)

            except Exception as exc:
                print("Monitor request failed:", type(exc).__name__)

            await asyncio.sleep(INTERVAL_SECONDS)

    if not samples:
        raise SystemExit("No thread-pool samples collected.")

    borrowed = [sample["borrowed_tokens"] for sample in samples]
    total = samples[0]["total_tokens"]
    saturated = sum(value >= total for value in borrowed)

    print("\n--- Live AnyIO Thread-Pool Results ---")
    print("Samples:", len(samples))
    print("Total tokens:", total)
    print("Peak borrowed:", max(borrowed))
    print("Average borrowed:", round(sum(borrowed) / len(borrowed), 2))
    print("Minimum available:", min(sample["available_tokens"] for sample in samples))
    print("Samples at full capacity:", saturated)
    print("Saturation percentage:", round(saturated / len(samples) * 100, 2))
    print("Started:", datetime.now(timezone.utc).isoformat())


if __name__ == "__main__":
    asyncio.run(main())
