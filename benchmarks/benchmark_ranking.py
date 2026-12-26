import json
import math
import platform
import statistics
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID, uuid5

from bamo.recommendation.candidate_generation.candidate import (
    CandidateScoreType,
    CandidateStrategy,
    RecommendationCandidate,
)
from bamo.recommendation.ranking import RankingService


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "benchmarks" / "results"

CANDIDATE_COUNTS = (100, 1_000, 5_000, 10_000)
WARMUPS = 2
REPEATS = 7

NAMESPACE = UUID("f3f50c7a-b327-5bfe-b60b-f32f09f6aa11")

STRATEGIES = (
    CandidateStrategy.SEMANTIC_SEARCH,
    CandidateStrategy.SIMILAR_PRODUCTS,
    CandidateStrategy.PERSONALIZED,
    CandidateStrategy.TRENDING,
    CandidateStrategy.FREQUENTLY_BOUGHT_TOGETHER,
    CandidateStrategy.COLD_START,
)

SCORE_TYPES = {
    CandidateStrategy.SEMANTIC_SEARCH: CandidateScoreType.SIMILARITY,
    CandidateStrategy.SIMILAR_PRODUCTS: CandidateScoreType.SIMILARITY,
    CandidateStrategy.PERSONALIZED: CandidateScoreType.SIMILARITY,
    CandidateStrategy.TRENDING:
        CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE,
    CandidateStrategy.FREQUENTLY_BOUGHT_TOGETHER:
        CandidateScoreType.DISTINCT_ELIGIBLE_ORDER_SUPPORT,
}


def make_candidate(strategy, index, created_at):
    product_id = uuid5(
        NAMESPACE,
        f"{strategy.value}-{index}",
    )

    if strategy == CandidateStrategy.COLD_START:
        if index % 2 == 0:
            origin = "trending"
            score_type = (
                CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE
            )
            raw_score = float((index % 1_000) + 1)
        else:
            origin = "catalog_fallback"
            score_type = CandidateScoreType.UNSCORED
            raw_score = None

        metadata = {"origin": origin}

    else:
        score_type = SCORE_TYPES[strategy]
        metadata = {}

        if strategy == CandidateStrategy.FREQUENTLY_BOUGHT_TOGETHER:
            raw_score = (index % 100) + 1
        elif strategy == CandidateStrategy.TRENDING:
            raw_score = float((index % 10_000) + 1)
        else:
            raw_score = ((index * 37) % 10_000) / 10_000

    if strategy == CandidateStrategy.COLD_START and metadata.get("origin") == "catalog_fallback":
        product_created_at = created_at - timedelta(
            days=index % 365
        )
    else:
        product_created_at = created_at

    product = type(
        "BenchmarkProduct",
        (),
        {
            "id": product_id,
            "created_at": product_created_at,
        },
    )()

    return RecommendationCandidate(
        product=product,
        strategy=strategy,
        raw_score=raw_score,
        score_type=score_type,
        metadata=metadata,
    )


def build_candidates(count, created_at):
    grouped = {
        strategy: [
            make_candidate(strategy, index, created_at)
            for index in range(count)
        ]
        for strategy in STRATEGIES
    }

    all_candidates = [
        candidate
        for index in range(count)
        for strategy in STRATEGIES
        for candidate in (grouped[strategy][index],)
    ]

    return grouped, all_candidates


def latency_summary(samples):
    ordered = sorted(samples)

    p95_index = min(
        len(ordered) - 1,
        math.ceil(0.95 * len(ordered)) - 1,
    )

    return {
        "runs": len(samples),
        "min_ms": round(min(samples) * 1_000, 3),
        "median_ms": round(statistics.median(samples) * 1_000, 3),
        "p95_ms": round(ordered[p95_index] * 1_000, 3),
        "max_ms": round(max(samples) * 1_000, 3),
    }


def measure(function):
    for _ in range(WARMUPS):
        function()

    samples = []

    for _ in range(REPEATS):
        start = time.perf_counter()
        function()
        samples.append(time.perf_counter() - start)

    return latency_summary(samples)


def validate_ranked_results(results, expected_count):
    if len(results) != expected_count:
        raise AssertionError(
            f"Expected {expected_count} results, got {len(results)}."
        )

    if any(item.rank != index for index, item in enumerate(results, 1)):
        raise AssertionError("Ranking positions are incorrect.")

    if any(
        not math.isfinite(item.ranking_score)
        for item in results
    ):
        raise AssertionError("Non-finite ranking score detected.")

    if any(
        not 0.0 <= item.ranking_score <= 1.0
        for item in results
    ):
        raise AssertionError("Normalized score is outside [0, 1].")

    ordering = [
        (
            -item.ranking_score,
            str(item.candidate.product.id),
        )
        for item in results
    ]

    if ordering != sorted(ordering):
        raise AssertionError("Ranking order is incorrect.")


def benchmark_individual_rankers(service, grouped, count):
    results = []

    for strategy in STRATEGIES:
        candidates = grouped[strategy]

        def run():
            ranked = service.rank_by_strategy(candidates)[strategy]
            validate_ranked_results(ranked, count)
            return ranked

        summary = measure(run)
        summary["strategy"] = strategy.value
        summary["candidate_count"] = count

        results.append(summary)

        print(
            f"  {strategy.value:30s} "
            f"{summary['median_ms']:10.3f} ms median"
        )

    return results


def benchmark_all_strategy_dispatch(service, candidates, count):
    expected_total = count * len(STRATEGIES)

    def run():
        ranked = service.rank_by_strategy(candidates)

        if set(ranked) != set(STRATEGIES):
            raise AssertionError("Strategy dispatch result is incomplete.")

        for strategy in STRATEGIES:
            validate_ranked_results(ranked[strategy], count)

        if sum(len(items) for items in ranked.values()) != expected_total:
            raise AssertionError("Dispatch lost or duplicated candidates.")

        return ranked

    summary = measure(run)
    summary["candidates_per_strategy"] = count
    summary["strategy_count"] = len(STRATEGIES)
    summary["total_candidates"] = expected_total

    print(
        f"  {'ALL SIX STRATEGIES':30s} "
        f"{summary['median_ms']:10.3f} ms median "
        f"({expected_total:,} candidates)"
    )

    return summary


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    service = RankingService()
    created_at = datetime.now(timezone.utc)

    individual_results = []
    dispatch_results = []

    print("BAMO ranking benchmark")
    print(f"Python: {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")
    print(f"Warmups: {WARMUPS}")
    print(f"Measured runs: {REPEATS}")
    print(f"Candidate counts per strategy: {CANDIDATE_COUNTS}")

    for count in CANDIDATE_COUNTS:
        print(f"\n========== {count:,} CANDIDATES PER STRATEGY ==========")

        grouped, all_candidates = build_candidates(
            count,
            created_at,
        )

        individual_results.extend(
            benchmark_individual_rankers(
                service,
                grouped,
                count,
            )
        )

        dispatch_results.append(
            benchmark_all_strategy_dispatch(
                service,
                all_candidates,
                count,
            )
        )

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%SZ"
    )

    report = {
        "benchmark": "bamo_ranking",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "warmups": WARMUPS,
        "measured_runs": REPEATS,
        "candidate_counts_per_strategy": list(CANDIDATE_COUNTS),
        "strategies": [strategy.value for strategy in STRATEGIES],
        "individual_rankers": individual_results,
        "all_strategy_dispatch": dispatch_results,
        "notes": [
            "Synthetic candidates; no database or ML model access.",
            "Candidate construction excluded from timed sections.",
            "Individual measurements include RankingService dispatch.",
            "All-strategy measurements include six strategy groups.",
            "Correctness assertions execute within each timed run.",
        ],
    }

    output_path = (
        RESULTS_DIR / f"bamo_ranking_{timestamp}.json"
    )

    output_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n========== BENCHMARK REPORT ==========")
    print(f"Report: {output_path}")
    print(f"Individual measurements: {len(individual_results)}")
    print(f"Full dispatch measurements: {len(dispatch_results)}")
    print("Benchmark completed successfully.")


if __name__ == "__main__":
    main()
