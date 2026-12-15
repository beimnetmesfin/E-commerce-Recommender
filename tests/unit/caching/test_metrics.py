from concurrent.futures import ThreadPoolExecutor

import pytest

from bamo.caching.metrics import CacheMetrics


def test_initial_metrics_are_zero():
    metrics = CacheMetrics()

    result = metrics.snapshot()

    assert result["counters"] == {
        "hits": 0,
        "misses": 0,
        "writes": 0,
        "read_errors": 0,
        "write_errors": 0,
        "invalid_entries": 0,
        "bypasses": 0,
    }
    assert result["hit_ratio"] == 0.0
    assert result["latency"]["read"]["operations"] == 0
    assert result["latency"]["write"]["operations"] == 0


def test_records_successful_cache_hit():
    metrics = CacheMetrics()

    metrics.record_read(0.010, "hit")

    result = metrics.snapshot()

    assert result["counters"]["hits"] == 1
    assert result["counters"]["misses"] == 0
    assert result["hit_ratio"] == 1.0


def test_records_cache_miss():
    metrics = CacheMetrics()

    metrics.record_read(0.020, "miss")

    result = metrics.snapshot()

    assert result["counters"]["misses"] == 1
    assert result["hit_ratio"] == 0.0


def test_invalid_entry_counts_as_invalid_and_miss():
    metrics = CacheMetrics()

    metrics.record_read(0.005, "invalid")

    result = metrics.snapshot()

    assert result["counters"]["invalid_entries"] == 1
    assert result["counters"]["misses"] == 1
    assert result["hit_ratio"] == 0.0


def test_read_error_is_not_counted_as_miss():
    metrics = CacheMetrics()

    metrics.record_read(0.030, "error")

    result = metrics.snapshot()

    assert result["counters"]["read_errors"] == 1
    assert result["counters"]["misses"] == 0
    assert result["hit_ratio"] == 0.0


def test_records_successful_write():
    metrics = CacheMetrics()

    metrics.record_write(0.015, success=True)

    result = metrics.snapshot()

    assert result["counters"]["writes"] == 1
    assert result["counters"]["write_errors"] == 0


def test_records_failed_write():
    metrics = CacheMetrics()

    metrics.record_write(0.025, success=False)

    result = metrics.snapshot()

    assert result["counters"]["writes"] == 0
    assert result["counters"]["write_errors"] == 1


def test_records_disabled_cache_bypass():
    metrics = CacheMetrics()

    metrics.record_bypass()

    result = metrics.snapshot()

    assert result["counters"]["bypasses"] == 1
    assert result["counters"]["misses"] == 0


def test_hit_ratio_uses_only_hits_and_misses():
    metrics = CacheMetrics()

    metrics.record_read(0.001, "hit")
    metrics.record_read(0.002, "hit")
    metrics.record_read(0.003, "miss")
    metrics.record_read(0.004, "error")
    metrics.record_bypass()

    result = metrics.snapshot()

    assert result["hit_ratio"] == pytest.approx(2 / 3, abs=0.0001)


def test_read_latency_statistics():
    metrics = CacheMetrics()

    metrics.record_read(0.010, "hit")
    metrics.record_read(0.030, "miss")

    latency = metrics.snapshot()["latency"]["read"]

    assert latency["operations"] == 2
    assert latency["total_ms"] == 40.0
    assert latency["average_ms"] == 20.0
    assert latency["max_ms"] == 30.0


def test_write_latency_statistics():
    metrics = CacheMetrics()

    metrics.record_write(0.010, success=True)
    metrics.record_write(0.030, success=False)

    latency = metrics.snapshot()["latency"]["write"]

    assert latency["operations"] == 2
    assert latency["total_ms"] == 40.0
    assert latency["average_ms"] == 20.0
    assert latency["max_ms"] == 30.0


def test_negative_latency_is_clamped_to_zero():
    metrics = CacheMetrics()

    metrics.record_read(-1.0, "hit")

    latency = metrics.snapshot()["latency"]["read"]

    assert latency["total_ms"] == 0.0
    assert latency["max_ms"] == 0.0


def test_unsupported_read_outcome_is_rejected():
    metrics = CacheMetrics()

    with pytest.raises(ValueError):
        metrics.record_read(0.01, "unknown")


def test_metrics_are_thread_safe():
    metrics = CacheMetrics()

    def record_operations(_):
        metrics.record_read(0.001, "hit")
        metrics.record_read(0.001, "miss")
        metrics.record_write(0.001, success=True)

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(record_operations, range(500)))

    result = metrics.snapshot()

    assert result["counters"]["hits"] == 500
    assert result["counters"]["misses"] == 500
    assert result["counters"]["writes"] == 500
    assert result["latency"]["read"]["operations"] == 1000
    assert result["latency"]["write"]["operations"] == 500
    assert result["hit_ratio"] == 0.5


def test_snapshot_does_not_expose_internal_mutable_state():
    metrics = CacheMetrics()
    metrics.record_read(0.01, "hit")

    first = metrics.snapshot()
    first["counters"]["hits"] = 999

    second = metrics.snapshot()

    assert second["counters"]["hits"] == 1
