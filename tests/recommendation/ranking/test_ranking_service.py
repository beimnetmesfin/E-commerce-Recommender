
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest

from bamo.recommendation.candidate_generation.candidate import (
    CandidateScoreType,
    CandidateStrategy,
    RecommendationCandidate,
)
from bamo.recommendation.ranking import RankingService


def make_product(
    *,
    created_at: datetime | None = None,
):
    return SimpleNamespace(
        id=uuid4(),
        created_at=created_at or datetime.now(timezone.utc),
    )


def make_candidate(
    strategy: CandidateStrategy,
    score_type: CandidateScoreType,
    raw_score: int | float | None,
    *,
    origin: str | None = None,
    created_at: datetime | None = None,
):
    metadata = {}

    if origin is not None:
        metadata["origin"] = origin

    return RecommendationCandidate(
        product=make_product(created_at=created_at),
        strategy=strategy,
        raw_score=raw_score,
        score_type=score_type,
        metadata=metadata,
    )


def test_ranking_service_registers_all_six_strategies():
    service = RankingService()

    candidates = [
        make_candidate(
            CandidateStrategy.SEMANTIC_SEARCH,
            CandidateScoreType.SIMILARITY,
            0.8,
        ),
        make_candidate(
            CandidateStrategy.SIMILAR_PRODUCTS,
            CandidateScoreType.SIMILARITY,
            0.8,
        ),
        make_candidate(
            CandidateStrategy.PERSONALIZED,
            CandidateScoreType.SIMILARITY,
            0.8,
        ),
        make_candidate(
            CandidateStrategy.TRENDING,
            CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE,
            10,
        ),
        make_candidate(
            CandidateStrategy.FREQUENTLY_BOUGHT_TOGETHER,
            CandidateScoreType.DISTINCT_ELIGIBLE_ORDER_SUPPORT,
            5,
        ),
        make_candidate(
            CandidateStrategy.COLD_START,
            CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE,
            10,
            origin="trending",
        ),
    ]

    results = service.rank_by_strategy(candidates)

    assert len(results) == 6
    assert all(results[strategy] for strategy in CandidateStrategy)


def test_similarity_ranker_orders_highest_score_first():
    service = RankingService()

    lower = make_candidate(
        CandidateStrategy.SEMANTIC_SEARCH,
        CandidateScoreType.SIMILARITY,
        0.3,
    )
    higher = make_candidate(
        CandidateStrategy.SEMANTIC_SEARCH,
        CandidateScoreType.SIMILARITY,
        0.9,
    )

    results = service.rank_by_strategy([lower, higher])
    ranked = results[CandidateStrategy.SEMANTIC_SEARCH]

    assert ranked[0].candidate is higher
    assert ranked[1].candidate is lower
    assert ranked[0].ranking_score == 1.0
    assert ranked[1].ranking_score == 0.0
    assert ranked[0].rank == 1
    assert ranked[1].rank == 2


def test_trending_ranker_uses_weighted_interaction_scores():
    service = RankingService()

    lower = make_candidate(
        CandidateStrategy.TRENDING,
        CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE,
        5,
    )
    higher = make_candidate(
        CandidateStrategy.TRENDING,
        CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE,
        100,
    )

    results = service.rank_by_strategy([lower, higher])
    ranked = results[CandidateStrategy.TRENDING]

    assert ranked[0].candidate is higher
    assert ranked[1].candidate is lower


def test_frequently_bought_together_uses_order_support():
    service = RankingService()

    lower = make_candidate(
        CandidateStrategy.FREQUENTLY_BOUGHT_TOGETHER,
        CandidateScoreType.DISTINCT_ELIGIBLE_ORDER_SUPPORT,
        2,
    )
    higher = make_candidate(
        CandidateStrategy.FREQUENTLY_BOUGHT_TOGETHER,
        CandidateScoreType.DISTINCT_ELIGIBLE_ORDER_SUPPORT,
        20,
    )

    results = service.rank_by_strategy([lower, higher])
    ranked = results[CandidateStrategy.FREQUENTLY_BOUGHT_TOGETHER]

    assert ranked[0].candidate is higher
    assert ranked[1].candidate is lower


def test_cold_start_trending_uses_interaction_score():
    service = RankingService()

    lower = make_candidate(
        CandidateStrategy.COLD_START,
        CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE,
        3,
        origin="trending",
    )
    higher = make_candidate(
        CandidateStrategy.COLD_START,
        CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE,
        30,
        origin="trending",
    )

    results = service.rank_by_strategy([lower, higher])
    ranked = results[CandidateStrategy.COLD_START]

    assert ranked[0].candidate is higher
    assert ranked[1].candidate is lower


def test_cold_start_catalog_fallback_uses_product_freshness():
    service = RankingService()

    older = make_candidate(
        CandidateStrategy.COLD_START,
        CandidateScoreType.UNSCORED,
        None,
        origin="catalog_fallback",
        created_at=datetime.now(timezone.utc) - timedelta(days=120),
    )
    newer = make_candidate(
        CandidateStrategy.COLD_START,
        CandidateScoreType.UNSCORED,
        None,
        origin="catalog_fallback",
        created_at=datetime.now(timezone.utc) - timedelta(days=2),
    )

    results = service.rank_by_strategy([older, newer])
    ranked = results[CandidateStrategy.COLD_START]

    assert ranked[0].candidate is newer
    assert ranked[1].candidate is older


def test_ranker_preserves_candidate_and_metadata():
    service = RankingService()

    candidate = RecommendationCandidate(
        product=make_product(),
        strategy=CandidateStrategy.TRENDING,
        raw_score=12,
        score_type=CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE,
        metadata={"source": "recent_events"},
    )

    results = service.rank_by_strategy([candidate])
    ranked = results[CandidateStrategy.TRENDING][0]

    assert ranked.candidate is candidate
    assert ranked.candidate.metadata["source"] == "recent_events"
    assert ranked.candidate.raw_score == 12


def test_same_product_can_be_ranked_in_multiple_strategies():
    service = RankingService()
    product = make_product()

    semantic = RecommendationCandidate(
        product=product,
        strategy=CandidateStrategy.SEMANTIC_SEARCH,
        raw_score=0.8,
        score_type=CandidateScoreType.SIMILARITY,
    )
    trending = RecommendationCandidate(
        product=product,
        strategy=CandidateStrategy.TRENDING,
        raw_score=10,
        score_type=CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE,
    )

    results = service.rank_by_strategy([semantic, trending])

    assert results[CandidateStrategy.SEMANTIC_SEARCH][0].candidate is semantic
    assert results[CandidateStrategy.TRENDING][0].candidate is trending


def test_ranker_rejects_mismatched_score_type():
    service = RankingService()

    invalid = make_candidate(
        CandidateStrategy.TRENDING,
        CandidateScoreType.SIMILARITY,
        0.8,
    )

    with pytest.raises(ValueError, match="expected"):
        service.rank_by_strategy([invalid])


def test_ranker_rejects_negative_trending_score():
    service = RankingService()

    invalid = make_candidate(
        CandidateStrategy.TRENDING,
        CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE,
        -2,
    )

    with pytest.raises(ValueError, match="non-negative"):
        service.rank_by_strategy([invalid])


def test_cold_start_rejects_unknown_origin():
    service = RankingService()

    invalid = make_candidate(
        CandidateStrategy.COLD_START,
        CandidateScoreType.UNSCORED,
        None,
        origin="unknown",
    )

    with pytest.raises(ValueError, match="valid origin"):
        service.rank_by_strategy([invalid])


def test_empty_input_returns_all_strategies_with_empty_results():
    service = RankingService()

    results = service.rank_by_strategy([])

    assert len(results) == 6
    assert all(result == () for result in results.values())
