import json
import math
import platform
import statistics
import sys
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid5

from bamo.recommendation.business_rules.context import (
    RecommendationContext,
)
from bamo.recommendation.business_rules.defaults import (
    get_default_recommendation_policy,
)
from bamo.recommendation.business_rules.engine import (
    BusinessRulesEngine,
)
from bamo.recommendation.candidate_generation.candidate import (
    CandidateScoreType,
    CandidateStrategy,
    RecommendationCandidate,
)
from bamo.recommendation.orchestration.diversity import (
    apply_category_diversity,
)
from bamo.recommendation.orchestration.fusion import (
    fuse_ranked_candidates,
)
from bamo.recommendation.orchestration.schemas import (
    OrchestrationConfig,
)
from bamo.recommendation.orchestration.service import (
    RecommendationOrchestrator,
)
from bamo.recommendation.ranking import RankingService


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "benchmarks" / "results"

CANDIDATE_COUNTS = (10, 20, 50, 100, 1_000)
WARMUPS = 2
REPEATS = 7

NAMESPACE = UUID("f3f50c7a-b327-5bfe-b60b-f32f09f6aa11")
TENANT_ID = UUID("f3f50c7a-b327-5bfe-b60b-f32f09f6aa11")

STRATEGIES = (
    CandidateStrategy.SEMANTIC_SEARCH,
    CandidateStrategy.SIMILAR_PRODUCTS,
    CandidateStrategy.PERSONALIZED,
    CandidateStrategy.TRENDING,
    CandidateStrategy.FREQUENTLY_BOUGHT_TOGETHER,
    CandidateStrategy.COLD_START,
)

SCORE_TYPES = {
    CandidateStrategy.SEMANTIC_SEARCH:
        CandidateScoreType.SIMILARITY,
    CandidateStrategy.SIMILAR_PRODUCTS:
        CandidateScoreType.SIMILARITY,
    CandidateStrategy.PERSONALIZED:
        CandidateScoreType.SIMILARITY,
    CandidateStrategy.TRENDING:
        CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE,
    CandidateStrategy.FREQUENTLY_BOUGHT_TOGETHER:
        CandidateScoreType.DISTINCT_ELIGIBLE_ORDER_SUPPORT,
}

CATEGORIES = (
    "Electronics",
    "Fashion",
    "Home",
    "Books",
    "Sports",
    "Beauty",
)


def make_candidate(strategy, index, created_at):
    # The same product ID across strategies intentionally creates overlap.
    product_id = uuid5(NAMESPACE, f"product-{index}")

    # Deterministic eligibility distribution.
    product_tenant_id = (
        TENANT_ID
        if index % 31 != 0
        else UUID("e60b70d2-1859-fab3-830a-ae557744d833")
    )

    is_active = index % 23 != 0
    stock = 0 if index % 19 == 0 else 10

    product_created_at = created_at - timedelta(
        days=index % 365
    )

    product = SimpleNamespace(
        id=product_id,
        tenant_id=product_tenant_id,
        is_active=is_active,
        stock=stock,
        category=CATEGORIES[index % len(CATEGORIES)],
        price=Decimal("100.00"),
        currency="ETB",
        created_at=product_created_at,
    )

    if strategy == CandidateStrategy.COLD_START:
        if index % 2 == 0:
            raw_score = float((index % 1_000) + 1)
            score_type = (
                CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE
            )
            metadata = {"origin": "trending"}
        else:
            raw_score = None
            score_type = CandidateScoreType.UNSCORED
            metadata = {"origin": "catalog_fallback"}

    else:
        score_type = SCORE_TYPES[strategy]
        metadata = {}

        if strategy == CandidateStrategy.FREQUENTLY_BOUGHT_TOGETHER:
            raw_score = (index % 100) + 1
        elif strategy == CandidateStrategy.TRENDING:
            raw_score = float((index % 10_000) + 1)
        else:
            raw_score = ((index * 37) % 10_000) / 10_000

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


def validate_ranked_results(ranked_by_strategy, expected_count):
    if set(ranked_by_strategy) != set(STRATEGIES):
        raise AssertionError("Ranking strategy groups are incomplete.")

    for strategy, results in ranked_by_strategy.items():
        if len(results) != expected_count:
            raise AssertionError(
                f"{strategy.value}: expected {expected_count}, "
                f"received {len(results)}."
            )

        if any(
            item.rank != position
            for position, item in enumerate(results, start=1)
        ):
            raise AssertionError("Ranking positions are incorrect.")

        if any(
            not math.isfinite(item.ranking_score)
            or not 0.0 <= item.ranking_score <= 1.0
            for item in results
        ):
            raise AssertionError("Invalid normalized ranking score.")


def validate_fused_results(fused):
    product_ids = [
        item.candidate.product.id
        for item in fused
    ]

    if len(product_ids) != len(set(product_ids)):
        raise AssertionError("Fusion returned duplicate product IDs.")

    for item in fused:
        if not item.contributions:
            raise AssertionError("Fused candidate has no contributions.")

        if not math.isfinite(item.fusion_score):
            raise AssertionError("Fusion score is not finite.")


def benchmark_count(count, ranking_service, business_engine,
                    orchestrator, context, policy, created_at):
    grouped, candidates = build_candidates(count, created_at)

    print(f"\n========== {count:,} CANDIDATES PER STRATEGY ==========")
    print(f"Input candidates: {len(candidates):,}")

    # Precompute and validate intermediate stages outside timed sections.
    business_result = business_engine.apply(
        candidates=candidates,
        context=context,
        policy=policy,
    )

    eligible = business_result.eligible_candidates

    ranked = ranking_service.rank_by_strategy(eligible)

    validate_ranked_results(
        ranked,
        sum(
            1
            for candidate in eligible
            for strategy in STRATEGIES
            if candidate.strategy == strategy
        ) // len(STRATEGIES)
        if all(
            sum(c.strategy == strategy for c in eligible)
            == sum(c.strategy == STRATEGIES[0] for c in eligible)
            for strategy in STRATEGIES
        )
        else None,
    ) if False else None

    # Validate each strategy using its actual eligible count.
    for strategy in STRATEGIES:
        expected = sum(
            candidate.strategy == strategy
            for candidate in eligible
        )

        if len(ranked[strategy]) != expected:
            raise AssertionError(
                f"Incorrect ranking count for {strategy.value}."
            )

        if any(
            item.rank != position
            for position, item in enumerate(ranked[strategy], start=1)
        ):
            raise AssertionError("Incorrect ranking positions.")

    fused = fuse_ranked_candidates(
        ranked_by_strategy=ranked,
        strategy_weights=orchestrator.config.strategy_weights,
        rrf_k=orchestrator.config.rrf_k,
    )

    validate_fused_results(fused)

    diversified = apply_category_diversity(
        candidates=fused,
        top_k=orchestrator.config.top_k,
        max_per_category=orchestrator.config.max_per_category,
    )

    if len(diversified) > orchestrator.config.top_k:
        raise AssertionError("Diversity exceeded top_k.")

    full_result = orchestrator.orchestrate(
        candidates=candidates,
        context=context,
        policy=policy,
    )

    if full_result.total_input if hasattr(full_result, "total_input") else False:
        raise AssertionError("Unexpected orchestration result.")

    if full_result.total_recommended != len(diversified):
        raise AssertionError("Full pipeline differs from stage results.")

    if full_result.total_excluded != business_result.total_excluded:
        raise AssertionError("Full pipeline exclusion count differs.")

    # Timed functions contain only the stage being measured.
    stage_functions = {
        "business_rules": lambda: business_engine.apply(
            candidates=candidates,
            context=context,
            policy=policy,
        ),
        "ranking": lambda: ranking_service.rank_by_strategy(eligible),
        "fusion": lambda: fuse_ranked_candidates(
            ranked_by_strategy=ranked,
            strategy_weights=orchestrator.config.strategy_weights,
            rrf_k=orchestrator.config.rrf_k,
        ),
        "diversity": lambda: apply_category_diversity(
            candidates=fused,
            top_k=orchestrator.config.top_k,
            max_per_category=orchestrator.config.max_per_category,
        ),
        "full_orchestration": lambda: orchestrator.orchestrate(
            candidates=candidates,
            context=context,
            policy=policy,
        ),
    }

    measurements = {}

    for stage_name, function in stage_functions.items():
        summary = measure(function)
        measurements[stage_name] = summary

        print(
            f"{stage_name:24s} "
            f"{summary['median_ms']:10.3f} ms median "
            f"(p95 {summary['p95_ms']:.3f} ms)"
        )

    return {
        "candidates_per_strategy": count,
        "input_candidates": len(candidates),
        "eligible_candidates": len(eligible),
        "excluded_candidates": business_result.total_excluded,
        "ranked_candidates": sum(
            len(items) for items in ranked.values()
        ),
        "unique_fused_products": len(fused),
        "final_recommendations": len(diversified),
        "stage_measurements": measurements,
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    created_at = datetime.now(timezone.utc)

    context = RecommendationContext(
        tenant_id=TENANT_ID,
    )

    policy = get_default_recommendation_policy()

    business_engine = BusinessRulesEngine()
    ranking_service = RankingService()

    config = OrchestrationConfig(
        top_k=10,
        max_per_category=3,
        rrf_k=60,
    )

    orchestrator = RecommendationOrchestrator(
        business_rules_engine=business_engine,
        ranking_service=ranking_service,
        config=config,
    )

    print("BAMO recommendation orchestration benchmark")
    print(f"Python: {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")
    print(f"Warmups: {WARMUPS}")
    print(f"Measured runs: {REPEATS}")
    print(f"Candidate counts per strategy: {CANDIDATE_COUNTS}")
    print(f"Strategies: {len(STRATEGIES)}")
    print("Database access: none")
    print("ML model access: none")

    results = []

    for count in CANDIDATE_COUNTS:
        result = benchmark_count(
            count=count,
            ranking_service=ranking_service,
            business_engine=business_engine,
            orchestrator=orchestrator,
            context=context,
            policy=policy,
            created_at=created_at,
        )

        results.append(result)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%SZ"
    )

    report = {
        "benchmark": "bamo_orchestration",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "warmups": WARMUPS,
        "measured_runs": REPEATS,
        "candidate_counts_per_strategy": list(CANDIDATE_COUNTS),
        "strategy_count": len(STRATEGIES),
        "strategies": [strategy.value for strategy in STRATEGIES],
        "configuration": {
            "top_k": config.top_k,
            "max_per_category": config.max_per_category,
            "rrf_k": config.rrf_k,
        },
        "results": results,
        "notes": [
            "Synthetic candidates; no database or ML model access.",
            "Six strategy groups use overlapping product IDs.",
            "Business rules include tenant, active, and stock filtering.",
            "Correctness checks run before timed measurements.",
            "Each stage is measured independently.",
            "Full orchestration includes all production validation stages.",
            "Synthetic stress results are not production API latency.",
        ],
    }

    output_path = (
        RESULTS_DIR / f"bamo_orchestration_{timestamp}.json"
    )

    output_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n========== BENCHMARK REPORT ==========")
    print(f"Report: {output_path}")
    print(f"Workloads measured: {len(results)}")
    print("Benchmark completed successfully.")


if __name__ == "__main__":
    main()
