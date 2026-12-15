
from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

from bamo.recommendation.business_rules.context import (
    RecommendationContext,
)
from bamo.recommendation.candidate_generation.candidate import (
    CandidateScoreType,
    CandidateStrategy,
    RecommendationCandidate,
)
from bamo.recommendation.orchestration import (
    RecommendationOrchestrator,
)


def make_product(tenant_id, category):
    return SimpleNamespace(
        id=uuid4(),
        tenant_id=tenant_id,
        is_active=True,
        stock=10,
        category=category,
        price=Decimal("100.00"),
        currency="ETB",
        created_at=datetime.now(timezone.utc),
    )


def make_candidate(
    product,
    strategy,
    raw_score,
    score_type,
    metadata=None,
):
    return RecommendationCandidate(
        product=product,
        strategy=strategy,
        raw_score=raw_score,
        score_type=score_type,
        metadata=metadata or {},
    )


def test_all_six_strategies_flow_through_complete_orchestration():
    tenant_id = uuid4()

    # One product is intentionally shared by two strategies.
    shared_product = make_product(tenant_id, "Electronics")

    similar_product = make_product(tenant_id, "Fashion")
    personalized_product = make_product(tenant_id, "Home")
    fbbt_product = make_product(tenant_id, "Books")
    cold_start_product = make_product(tenant_id, "Accessories")

    candidates = [
        make_candidate(
            product=shared_product,
            strategy=CandidateStrategy.SEMANTIC_SEARCH,
            raw_score=0.95,
            score_type=CandidateScoreType.SIMILARITY,
        ),
        make_candidate(
            product=similar_product,
            strategy=CandidateStrategy.SIMILAR_PRODUCTS,
            raw_score=0.88,
            score_type=CandidateScoreType.SIMILARITY,
        ),
        make_candidate(
            product=personalized_product,
            strategy=CandidateStrategy.PERSONALIZED,
            raw_score=0.91,
            score_type=CandidateScoreType.SIMILARITY,
        ),
        make_candidate(
            product=shared_product,
            strategy=CandidateStrategy.TRENDING,
            raw_score=25,
            score_type=(
                CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE
            ),
        ),
        make_candidate(
            product=fbbt_product,
            strategy=CandidateStrategy.FREQUENTLY_BOUGHT_TOGETHER,
            raw_score=8,
            score_type=(
                CandidateScoreType.DISTINCT_ELIGIBLE_ORDER_SUPPORT
            ),
        ),
        make_candidate(
            product=cold_start_product,
            strategy=CandidateStrategy.COLD_START,
            raw_score=12,
            score_type=(
                CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE
            ),
            metadata={"origin": "trending"},
        ),
    ]

    orchestrator = RecommendationOrchestrator()

    result = orchestrator.orchestrate(
        candidates=candidates,
        context=RecommendationContext(tenant_id=tenant_id),
    )

    # Every strategy must have its own ranking result.
    assert set(result.ranked_by_strategy) == set(CandidateStrategy)

    for strategy in CandidateStrategy:
        ranked = result.ranked_by_strategy[strategy]

        assert len(ranked) == 1
        assert ranked[0].candidate.strategy == strategy
        assert ranked[0].rank == 1

    # Six strategy candidates contain five unique products.
    assert result.total_recommended == 5
    assert result.total_excluded == 0

    # The shared product receives contributions from both strategies.
    shared_recommendation = next(
        recommendation
        for recommendation in result.recommendations
        if recommendation.candidate.product.id == shared_product.id
    )

    assert len(shared_recommendation.contributions) == 2

    assert {
        contribution.strategy
        for contribution in shared_recommendation.contributions
    } == {
        CandidateStrategy.SEMANTIC_SEARCH,
        CandidateStrategy.TRENDING,
    }

    # Two first-place strategy contributions give this product
    # a stronger fusion score than a product with one contribution.
    assert result.recommendations[0].candidate.product.id == (
        shared_product.id
    )

    assert shared_recommendation.score > (
        result.recommendations[1].score
    )

    # Every final recommendation has a sequential final rank.
    assert [
        recommendation.rank
        for recommendation in result.recommendations
    ] == [1, 2, 3, 4, 5]
