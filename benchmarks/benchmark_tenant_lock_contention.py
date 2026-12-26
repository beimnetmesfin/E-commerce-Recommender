
from __future__ import annotations

import argparse
import importlib.machinery
import importlib.util
import statistics
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from uuid import uuid4

import numpy as np


def load_old_manager_class(path: Path):
    """Load the saved old implementation without replacing the current module."""
    module_name = "bamo_old_index_manager"

    loader = importlib.machinery.SourceFileLoader(module_name, str(path))
    spec = importlib.util.spec_from_loader(module_name, loader)
    if spec is None:
        raise RuntimeError(f"Cannot load old implementation from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    loader.exec_module(module)

    return module.IndexManager


def run_trial(manager_class, storage_dir: Path, pause_seconds: float):
    manager = manager_class(dimension=3, storage_dir=storage_dir)

    tenant_a = uuid4()
    tenant_b = uuid4()

    product_a = uuid4()
    product_b = uuid4()

    manager.add_products(
        tenant_a,
        [product_a],
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
    )

    manager.add_products(
        tenant_b,
        [product_b],
        np.array([[0.0, 1.0, 0.0]], dtype=np.float32),
    )

    save_entered = Event()
    release_save = Event()
    search_finished = Event()

    store_a = manager._tenant_indexes[tenant_a].store
    original_save = store_a.save

    def paused_save(path):
        save_entered.set()

        if not release_save.wait(timeout=15):
            raise TimeoutError("Benchmark did not release paused save.")

        return original_save(path)

    store_a.save = paused_save

    def save_tenant_a():
        return manager.save_tenant(tenant_a)

    def search_tenant_b():
        result = manager.search(
            tenant_b,
            np.array([0.0, 1.0, 0.0], dtype=np.float32),
            k=1,
        )
        search_finished.set()
        return result

    with ThreadPoolExecutor(max_workers=2) as executor:
        save_future = executor.submit(save_tenant_a)

        if not save_entered.wait(timeout=10):
            release_save.set()
            raise TimeoutError("Tenant A save did not reach paused point.")

        search_start = time.perf_counter()
        search_future = executor.submit(search_tenant_b)

        completed_during_pause = search_finished.wait(
            timeout=pause_seconds
        )

        release_save.set()

        search_result = search_future.result(timeout=15)
        save_future.result(timeout=15)

        total_search_ms = (
            time.perf_counter() - search_start
        ) * 1000.0

    if not search_result or search_result[0][0][0] != product_b:
        raise AssertionError("Tenant B search returned incorrect product.")

    return {
        "completed_during_pause": completed_during_pause,
        "total_search_ms": total_search_ms,
    }


def run_version(name, manager_class, storage_root, trials, pause_seconds):
    results = []

    for trial_number in range(trials):
        trial_dir = storage_root / f"{name}_{trial_number}"
        trial_dir.mkdir(parents=True, exist_ok=True)

        result = run_trial(
            manager_class,
            trial_dir,
            pause_seconds,
        )
        results.append(result)

    latencies = [item["total_search_ms"] for item in results]
    completed = sum(
        item["completed_during_pause"] for item in results
    )

    print(f"\n========== {name} ==========")
    print(f"Trials: {trials}")
    print(f"Completed during save pause: {completed}/{trials}")
    print(f"Median search latency: {statistics.median(latencies):.2f} ms")
    print(f"Mean search latency: {statistics.mean(latencies):.2f} ms")
    print(f"Min search latency: {min(latencies):.2f} ms")
    print(f"Max search latency: {max(latencies):.2f} ms")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Compare global and per-tenant IndexManager locking."
    )
    parser.add_argument(
        "--old-file",
        default="index_manager.py.before_tenant_lock_optimization",
    )
    parser.add_argument(
        "--current-file",
        default="src/bamo/ml/vector_store/index_manager.py",
    )
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--pause-seconds", type=float, default=0.5)

    args = parser.parse_args()

    if args.trials < 1:
        parser.error("--trials must be at least 1")

    if args.pause_seconds <= 0:
        parser.error("--pause-seconds must be positive")

    old_path = Path(args.old_file).resolve()
    current_path = Path(args.current_file).resolve()

    if not old_path.is_file():
        parser.error(f"Old implementation not found: {old_path}")

    if not current_path.is_file():
        parser.error(f"Current implementation not found: {current_path}")

    OldIndexManager = load_old_manager_class(old_path)

    from bamo.ml.vector_store.index_manager import IndexManager as CurrentIndexManager

    with tempfile.TemporaryDirectory(
        prefix="bamo_lock_benchmark_"
    ) as temp_dir:
        storage_root = Path(temp_dir)

        run_version(
            "OLD_GLOBAL_LOCK",
            OldIndexManager,
            storage_root,
            args.trials,
            args.pause_seconds,
        )

        run_version(
            "NEW_TENANT_LOCKS",
            CurrentIndexManager,
            storage_root,
            args.trials,
            args.pause_seconds,
        )


if __name__ == "__main__":
    main()
