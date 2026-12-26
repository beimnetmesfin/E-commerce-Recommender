import asyncio
import json
import statistics
from time import perf_counter_ns

from bamo.core.request_size_limit import RequestBodyLimitMiddleware


WARMUP = 1000
ITERATIONS = 10000


async def terminal_app(scope, receive, send):
    await send({
        "type": "http.response.start",
        "status": 204,
        "headers": [],
    })
    await send({
        "type": "http.response.body",
        "body": b"",
    })


async def run_once(app):
    messages = [
        {
            "type": "http.request",
            "body": b"",
            "more_body": False,
        }
    ]

    async def receive():
        if messages:
            return messages.pop(0)
        return {"type": "http.disconnect"}

    async def send(message):
        pass

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/health",
        "raw_path": b"/health",
        "query_string": b"",
        "headers": [],
        "server": ("127.0.0.1", 8000),
        "client": ("127.0.0.1", 50000),
    }

    await app(scope, receive, send)


async def measure(app):
    for _ in range(WARMUP):
        await run_once(app)

    samples = []

    for _ in range(ITERATIONS):
        start = perf_counter_ns()
        await run_once(app)
        samples.append((perf_counter_ns() - start) / 1_000_000)

    ordered = sorted(samples)

    return {
        "median_ms": round(statistics.median(samples), 6),
        "p95_ms": round(ordered[int(len(ordered) * 0.95)], 6),
        "p99_ms": round(ordered[int(len(ordered) * 0.99)], 6),
        "iterations": ITERATIONS,
    }


async def main():
    middleware_app = RequestBodyLimitMiddleware(
        terminal_app,
        max_body_size=1024 * 1024,
    )

    without_middleware = await measure(terminal_app)
    with_middleware = await measure(middleware_app)

    print(json.dumps({
        "benchmark": "request_size_middleware_isolated",
        "warmup": WARMUP,
        "results": {
            "without_middleware": without_middleware,
            "with_request_size_middleware": with_middleware,
        },
    }, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
