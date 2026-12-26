import argparse
import json
import platform
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import faiss
import numpy as np
import torch

from bamo.ml.embeddings.service import EmbeddingService
from bamo.ml.vector_store.faiss_store import FaissStore
from bamo.ml.vector_store.index_manager import IndexManager


MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DIMENSION = 384


def timed_call(function):
    start = time.perf_counter()
    result = function()
    elapsed = time.perf_counter() - start
    return result, elapsed


def percentile(values, percent):
    return float(np.percentile(np.asarray(values, dtype=np.float64), percent))


def latency_summary(samples):
    return {
        "runs": len(samples),
        "min_ms": round(min(samples) * 1000, 3),
        "median_ms": round(statistics.median(samples) * 1000, 3),
        "p95_ms": round(percentile(samples, 95) * 1000, 3),
        "p99_ms": round(percentile(samples, 99) * 1000, 3),
        "max_ms": round(max(samples) * 1000, 3),
    }


def measure(function, warmups, repeats):
    for _ in range(warmups):
        function()

    samples = []
    for _ in range(repeats):
        _, elapsed = timed_call(function)
        samples.append(elapsed)

    return latency_summary(samples)


def make_product_texts(count):
    categories = [
        "Electronics",
        "Clothing",
        "Home and Kitchen",
        "Books",
        "Beauty",
        "Sports",
        "Mobile Accessories",
        "Office Supplies",
    ]

    return [
        (
            f"Product title: Benchmark product number {i}. "
            f"Description: A representative catalog item for "
            f"measuring multilingual semantic embedding throughput. "
            f"Category: {categories[i % len(categories)]}. "
            f"Subcategory: General merchandise."
        )
        for i in range(count)
    ]


def benchmark_embeddings(service, counts, warmups, repeats):
    results = []

    for count in counts:
        texts = make_product_texts(count)

        # Warm up the model and runtime before measuring.
        service.encode(texts[:min(8, count)], batch_size=32)

        samples = []
        for _ in range(repeats):
            _, elapsed = timed_call(
                lambda: service.encode(texts, batch_size=32)
            )
            samples.append(elapsed)

        summary = latency_summary(samples)
        summary["product_count"] = count
        summary["batch_size"] = 32
        summary["products_per_second_median"] = round(
            count / statistics.median(samples), 2
        )
        results.append(summary)

    return results


def benchmark_faiss(sizes, warmups, repeats, query_count):
    results = []

    for size in sizes:
        rng = np.random.default_rng(42 + size)

        vectors = rng.normal(
            size=(size, DIMENSION)
        ).astype(np.float32)

        faiss.normalize_L2(vectors)

        query_vectors = rng.normal(
            size=(query_count, DIMENSION)
        ).astype(np.float32)

        faiss.normalize_L2(query_vectors)

        ids = np.arange(1, size + 1, dtype=np.int64)

        store = FaissStore(dimension=DIMENSION)

        _, add_seconds = timed_call(
            lambda: store.add(vectors, ids)
        )

        search_result = measure(
            lambda: store.search(query_vectors, k=10),
            warmups,
            repeats,
        )

        with tempfile.TemporaryDirectory(
            prefix="bamo-faiss-benchmark-"
        ) as temp_dir:
            index_path = Path(temp_dir) / "index.faiss"

            _, save_seconds = timed_call(
                lambda: store.save(index_path)
            )

            loaded_store, load_seconds = timed_call(
                lambda: FaissStore.load(
                    index_path,
                    expected_dimension=DIMENSION,
                )
            )

            loaded_search_result = measure(
                lambda: loaded_store.search(
                    query_vectors,
                    k=10,
                ),
                warmups,
                repeats,
            )

            index_bytes = index_path.stat().st_size

        results.append({
            "catalog_size": size,
            "dimension": DIMENSION,
            "query_count": query_count,
            "top_k": 10,
            "vector_payload_mib": round(
                vectors.nbytes / (1024 * 1024), 3
            ),
            "index_file_mib": round(
                index_bytes / (1024 * 1024), 3
            ),
            "index_add_seconds": round(add_seconds, 4),
            "index_save_seconds": round(save_seconds, 4),
            "index_load_seconds": round(load_seconds, 4),
            "search_latency": search_result,
            "loaded_index_search_latency": loaded_search_result,
        })

    return results


def benchmark_index_manager(sizes, warmups, repeats):
    results = []

    for size in sizes:
        rng = np.random.default_rng(1000 + size)

        vectors = rng.normal(
            size=(size, DIMENSION)
        ).astype(np.float32)

        faiss.normalize_L2(vectors)

        product_ids = [uuid4() for _ in range(size)]
        tenant_id = uuid4()
        query = rng.normal(size=(1, DIMENSION)).astype(np.float32)
        faiss.normalize_L2(query)

        with tempfile.TemporaryDirectory(
            prefix="bamo-index-manager-benchmark-"
        ) as temp_dir:
            manager = IndexManager(
                dimension=DIMENSION,
                storage_dir=Path(temp_dir) / "tenant_indexes",
            )

            _, add_seconds = timed_call(
                lambda: manager.add_products(
                    tenant_id,
                    product_ids,
                    vectors,
                )
            )

            search_latency = measure(
                lambda: manager.search(
                    tenant_id,
                    query,
                    k=10,
                ),
                warmups,
                repeats,
            )

            snapshot_path, save_seconds = timed_call(
                lambda: manager.save_tenant(tenant_id)
            )

            new_manager = IndexManager(
                dimension=DIMENSION,
                storage_dir=Path(temp_dir) / "tenant_indexes",
            )

            _, load_seconds = timed_call(
                lambda: new_manager.load_tenant(tenant_id)
            )

            loaded_search_latency = measure(
                lambda: new_manager.search(
                    tenant_id,
                    query,
                    k=10,
                ),
                warmups,
                repeats,
            )

            snapshot_bytes = sum(
                file.stat().st_size
                for file in snapshot_path.rglob("*")
                if file.is_file()
            )

        results.append({
            "catalog_size": size,
            "index_manager_add_seconds": round(add_seconds, 4),
            "index_manager_save_seconds": round(save_seconds, 4),
            "index_manager_load_seconds": round(load_seconds, 4),
            "snapshot_size_mib": round(
                snapshot_bytes / (1024 * 1024), 3
            ),
            "in_memory_search_latency": search_latency,
            "loaded_snapshot_search_latency": loaded_search_latency,
        })

    return results


def main():
    parser = argparse.ArgumentParser(
        description="BAMO local ML and FAISS performance baseline."
    )

    parser.add_argument(
        "--embedding-counts",
        nargs="+",
        type=int,
        default=[32, 128, 512],
    )

    parser.add_argument(
        "--faiss-sizes",
        nargs="+",
        type=int,
        default=[1000, 10000, 50000],
    )

    parser.add_argument(
        "--manager-sizes",
        nargs="+",
        type=int,
        default=[1000, 10000],
    )

    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--query-count", type=int, default=1)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results"),
    )

    args = parser.parse_args()

    if args.warmups < 0 or args.repeats < 3:
        parser.error("Use warmups >= 0 and repeats >= 3.")

    if args.query_count <= 0:
        parser.error("query-count must be positive.")

    for values in (
        args.embedding_counts,
        args.faiss_sizes,
        args.manager_sizes,
    ):
        if any(value <= 0 for value in values):
            parser.error("All benchmark sizes must be positive.")

    environment = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "cpu_count": __import__("os").cpu_count(),
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "torch_cuda_available": torch.cuda.is_available(),
        "torch_threads": torch.get_num_threads(),
        "faiss_version": faiss.__version__,
        "embedding_model": MODEL_NAME,
        "embedding_dimension": DIMENSION,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "query_count": args.query_count,
        "database_access": False,
        "redis_access": False,
        "benchmark_scope": "local CPU ML and FAISS baseline",
    }

    print("\n========== MODEL INITIALIZATION ==========")
    print("Loading the real BAMO embedding service...")

    service, model_init_seconds = timed_call(
        lambda: EmbeddingService(
            model_name=MODEL_NAME,
            expected_dimension=DIMENSION,
        )
    )

    environment["embedding_model_initialization_seconds"] = round(
        model_init_seconds, 3
    )

    print(
        "Model initialized in "
        f"{model_init_seconds:.3f} seconds."
    )

    print("\n========== EMBEDDING THROUGHPUT ==========")
    embedding_results = benchmark_embeddings(
        service,
        args.embedding_counts,
        args.warmups,
        args.repeats,
    )

    for result in embedding_results:
        print(
            f"{result['product_count']} texts: "
            f"median={result['median_ms']} ms, "
            f"p95={result['p95_ms']} ms, "
            f"products/s={result['products_per_second_median']}"
        )

    print("\n========== FAISS SEARCH / SAVE / LOAD ==========")
    faiss_results = benchmark_faiss(
        args.faiss_sizes,
        args.warmups,
        args.repeats,
        args.query_count,
    )

    for result in faiss_results:
        print(
            f"{result['catalog_size']} vectors: "
            f"search p95={result['search_latency']['p95_ms']} ms, "
            f"save={result['index_save_seconds']} s, "
            f"load={result['index_load_seconds']} s"
        )

    print("\n========== BAMO INDEX MANAGER ==========")
    manager_results = benchmark_index_manager(
        args.manager_sizes,
        args.warmups,
        args.repeats,
    )

    for result in manager_results:
        print(
            f"{result['catalog_size']} products: "
            f"search p95="
            f"{result['in_memory_search_latency']['p95_ms']} ms, "
            f"snapshot save={result['index_manager_save_seconds']} s, "
            f"snapshot load={result['index_manager_load_seconds']} s"
        )

    report = {
        "environment": environment,
        "embedding_benchmark": embedding_results,
        "faiss_benchmark": faiss_results,
        "index_manager_benchmark": manager_results,
        "notes": [
            "Model initialization measures loading in this process; "
            "it is not a guaranteed OS-cold or network download test.",
            "Embedding input is synthetic representative product text.",
            "FAISS vectors are deterministic random normalized vectors.",
            "No application database, Redis, production API, or worker "
            "was accessed.",
            "Results describe this local machine only.",
        ],
    }

    args.output.mkdir(parents=True, exist_ok=True)

    filename = (
        "bamo_ml_baseline_"
        + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + ".json"
    )

    report_path = args.output / filename
    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n========== REPORT ==========")
    print(report_path.resolve())
    print("Benchmark completed.")


if __name__ == "__main__":
    main()
