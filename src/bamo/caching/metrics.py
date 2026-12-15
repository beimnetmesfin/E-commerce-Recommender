from threading import Lock
from typing import Literal


ReadOutcome = Literal["hit", "miss", "error", "invalid"]


class CacheMetrics:
    """
    Thread-safe, process-local metrics for recommendation caching.

    Metrics are shared by all recommendation endpoints in one API worker.
    They are reset when that worker restarts.
    """

    def __init__(self) -> None:
        self._lock = Lock()

        self._hits = 0
        self._misses = 0
        self._writes = 0
        self._read_errors = 0
        self._write_errors = 0
        self._invalid_entries = 0
        self._bypasses = 0

        self._read_latency_count = 0
        self._read_latency_total_ms = 0.0
        self._read_latency_max_ms = 0.0

        self._write_latency_count = 0
        self._write_latency_total_ms = 0.0
        self._write_latency_max_ms = 0.0

    def record_bypass(self) -> None:
        """Record a cache lookup skipped because Redis is unavailable."""
        with self._lock:
            self._bypasses += 1

    def record_read(
        self,
        duration_seconds: float,
        outcome: ReadOutcome,
    ) -> None:
        """Record one Redis read result and its latency."""

        if outcome not in {"hit", "miss", "error", "invalid"}:
            raise ValueError("Unsupported cache read outcome.")

        latency_ms = max(0.0, duration_seconds * 1000)

        with self._lock:
            self._read_latency_count += 1
            self._read_latency_total_ms += latency_ms
            self._read_latency_max_ms = max(
                self._read_latency_max_ms,
                latency_ms,
            )

            if outcome == "hit":
                self._hits += 1
            elif outcome == "miss":
                self._misses += 1
            elif outcome == "error":
                self._read_errors += 1
            elif outcome == "invalid":
                self._invalid_entries += 1
                self._misses += 1

    def record_write(
        self,
        duration_seconds: float,
        success: bool,
    ) -> None:
        """Record one Redis write result and its latency."""

        latency_ms = max(0.0, duration_seconds * 1000)

        with self._lock:
            self._write_latency_count += 1
            self._write_latency_total_ms += latency_ms
            self._write_latency_max_ms = max(
                self._write_latency_max_ms,
                latency_ms,
            )

            if success:
                self._writes += 1
            else:
                self._write_errors += 1

    @staticmethod
    def _latency_snapshot(
        count: int,
        total_ms: float,
        max_ms: float,
    ) -> dict[str, float | int]:
        return {
            "operations": count,
            "total_ms": round(total_ms, 3),
            "average_ms": round(total_ms / count, 3) if count else 0.0,
            "max_ms": round(max_ms, 3),
        }

    def snapshot(self) -> dict:
        """
        Return a consistent snapshot without exposing mutable internal state.

        Hit ratio is calculated from actual successful lookups and misses.
        Redis errors and disabled-cache bypasses are excluded.
        Invalid entries count as misses because they cannot be used.
        """

        with self._lock:
            hits = self._hits
            misses = self._misses
            lookups = hits + misses

            return {
                "counters": {
                    "hits": hits,
                    "misses": misses,
                    "writes": self._writes,
                    "read_errors": self._read_errors,
                    "write_errors": self._write_errors,
                    "invalid_entries": self._invalid_entries,
                    "bypasses": self._bypasses,
                },
                "hit_ratio": (
                    round(hits / lookups, 4)
                    if lookups
                    else 0.0
                ),
                "latency": {
                    "read": self._latency_snapshot(
                        self._read_latency_count,
                        self._read_latency_total_ms,
                        self._read_latency_max_ms,
                    ),
                    "write": self._latency_snapshot(
                        self._write_latency_count,
                        self._write_latency_total_ms,
                        self._write_latency_max_ms,
                    ),
                },
            }
