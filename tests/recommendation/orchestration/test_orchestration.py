
from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

import pytest

from bamo.recommendation.business_rules.context import RecommendationContext
from bamo.recommendation.candidate_generation.candidate import (
    CandidateScoreType,
    CandidateStrategy,
    RecommendationCandidate,
)
from bamo.recommendation.orchestration import (
    OrchestrationConfig,
    RecommendationOrchestrator,
)
from bamo.recommendation.orchestration.diversity import (
    apply_category_diversity,
)
from bamo.recommendation.orchestration.fusion import (
    fuse_ranked_candidates,
)
from bamo.recommendation.orchestration.schemas import (
    FusedCandidate,
    StrategyContribution,
)
from bamo.recommendation.ranking.schemas import RankedCandidate


def make_product(
    *,
    tenant_id=None,
    category="Electronics",
):
    return SimpleNamespace(
        id=uuid4(),
        tenant_id=tenant_id or uuid4(),
        is_active=True,
        stock=10,
        category=category,
        price=Decimal("100.00"),
        currency="ETB",
        created_at=datetime.now(timezone.utc),
    )


def make_candidate(
    product,
    strategy=CandidateStrategy.SEMANTIC_SEARCH,
    raw_score=0.8,
    score_type=CandidateScoreType.SIMILARITY,
    metadata=None,
):
    return RecommendationCandidate(
        product=product,
        strategy=strategy,
        raw_score=raw_score,
        score_type=score_type,
        metadata=metadata or {},
    )


def make_ranked(
    candidate,
    rank,
    ranking_score=1.0,
):
    return RankedCandidate(
        candidate=candidate,
        ranking_score=ranking_score,
        rank=rank,
    )


def make_context(tenant_id):
    return RecommendationContext(tenant_id=tenant_id)


def test_orchestrator_applies_business_rules_and_ranking():
    tenant_id = uuid4()
    product = make_product(tenant_id=tenant_id)

    candidate = make_candidate(product)

    result = RecommendationOrchestrator().orchestrate(
        candidates=[candidate],
        context=make_context(tenant_id),
    )

    assert result.total_recommended == 1
    assert result.total_excluded == 0
    assert result.recommendations[0].candidate is candidate
    assert result.recommendations[0].rank == 1


def test_orchestrator_excludes_products_from_other_tenants():
    tenant_id = uuid4()

    valid = make_candidate(
        make_product(tenant_id=tenant_id)
    )
    invalid = make_candidate(
        make_product(tenant_id=uuid4())
    )

    result = RecommendationOrchestrator().orchestrate(
        candidates=[valid, invalid],
        context=make_context(tenant_id),
    )

    assert result.total_recommended == 1
    assert result.total_excluded == 1
    assert result.recommendations[0].candidate is valid
    assert (
        result.business_rules_result.excluded_candidates[0].reasons
        == ("tenant_mismatch",)
    )


def test_same_product_is_deduplicated_with_all_strategy_provenance():
    tenant_id = uuid4()
    product = make_product(tenant_id=tenant_id)

    semantic = make_candidate(
        product,
        strategy=CandidateStrategy.SEMANTIC_SEARCH,
        raw_score=0.9,
    )
    trending = make_candidate(
        product,
        strategy=CandidateStrategy.TRENDING,
        raw_score=20,
        score_type=(
            CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE
        ),
    )

    result = RecommendationOrchestrator().orchestrate(
        candidates=[semantic, trending],
        context=make_context(tenant_id),
    )

    assert result.total_recommended == 1

    recommendation = result.recommendations[0]

    assert len(recommendation.contributions) == 2
    assert {
        contribution.strategy
        for contribution in recommendation.contributions
    } == {
        CandidateStrategy.SEMANTIC_SEARCH,
        CandidateStrategy.TRENDING,
    }


def test_fusion_uses_reciprocal_rank_not_raw_scores():
    tenant_id = uuid4()

    first = make_candidate(
        make_product(tenant_id=tenant_id),
        CandidateStrategy.SEMANTIC_SEARCH,
        raw_score=0.99,
    )
    second = make_candidate(
        make_product(tenant_id=tenant_id),
        CandidateStrategy.SEMANTIC_SEARCH,
        raw_score=0.10,
    )

    ranked = {
        CandidateStrategy.SEMANTIC_SEARCH: (
            make_ranked(first, rank=1),
            make_ranked(second, rank=2),
        )
    }

    fused = fuse_ranked_candidates(
        ranked_by_strategy=ranked,
        strategy_weights={
            CandidateStrategy.SEMANTIC_SEARCH: 1.0,
        },
        rrf_k=60,
    )

    assert fused[0].candidate is first
    assert fused[0].fusion_score == pytest.approx(1 / 61)
    assert fused[1].candidate is second
    assert fused[1].fusion_score == pytest.approx(1 / 62)


def test_fusion_combines_contributions_from_multiple_strategies():
    tenant_id = uuid4()
    product = make_product(tenant_id=tenant_id)

    semantic = make_candidate(
        product,
        CandidateStrategy.SEMANTIC_SEARCH,
    )
    trending = make_candidate(
        product,
        CandidateStrategy.TRENDING,
        raw_score=10,
        score_type=(
            CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE
        ),
    )

    fused = fuse_ranked_candidates(
        ranked_by_strategy={
            CandidateStrategy.SEMANTIC_SEARCH: (
                make_ranked(semantic, 1),
            ),
            CandidateStrategy.TRENDING: (
                make_ranked(trending, 1),
            ),
        },
        strategy_weights={
            CandidateStrategy.SEMANTIC_SEARCH: 1.0,
            CandidateStrategy.TRENDING: 1.0,
        },
    )

    assert len(fused) == 1
    assert len(fused[0].contributions) == 2
    assert fused[0].fusion_score == pytest.approx(2 / 61)


def test_category_diversity_uses_second_pass_to_fill_top_k():
    tenant_id = uuid4()

    first = make_candidate(
        make_product(tenant_id=tenant_id, category="Electronics")
    )
    second = make_candidate(
        make_product(tenant_id=tenant_id, category="Electronics")
    )
    third = make_candidate(
        make_product(tenant_id=tenant_id, category="Fashion")
    )

    fused = tuple(
        FusedCandidate(
            candidate=candidate,
            fusion_score=score,
            contributions=(
                StrategyContribution(
                    candidate=candidate,
                    strategy=CandidateStrategy.SEMANTIC_SEARCH,
                    strategy_rank=rank,
                    ranking_score=1.0,
                    fusion_score=score,
                ),
            ),
            best_rank=rank,
        )
        for candidate, score, rank in (
            (first, 0.9, 1),
            (second, 0.8, 2),
            (third, 0.7, 3),
        )
    )

    result = apply_category_diversity(
        candidates=fused,
        top_k=3,
        max_per_category=1,
    )

    assert [item.candidate for item in result] == [
        first,
        third,
        second,
    ]


def test_empty_candidates_return_empty_recommendations():
    tenant_id = uuid4()

    result = RecommendationOrchestrator().orchestrate(
        candidates=[],
        context=make_context(tenant_id),
    )

    assert result.recommendations == ()
    assert result.total_recommended == 0
    assert result.total_excluded == 0


def test_orchestration_config_rejects_invalid_weights():
    with pytest.raises(ValueError, match="positive"):
        OrchestrationConfig(
            strategy_weights={
                CandidateStrategy.SEMANTIC_SEARCH: 0.0,
            }
        )


def test_orchestration_config_rejects_invalid_top_k():
    with pytest.raises(ValueError, match="top_k"):
        OrchestrationConfig(top_k=0)


def test_orchestrator_rejects_unapproved_candidate_from_custom_ranker():
    tenant_id = uuid4()

    approved = make_candidate(
        make_product(tenant_id=tenant_id)
    )
    injected = make_candidate(
        make_product(tenant_id=tenant_id)
    )

    class MaliciousRankingService:
        def rank_by_strategy(self, candidates):
            return {
                CandidateStrategy.SEMANTIC_SEARCH: (
                    RankedCandidate(
                        candidate=injected,
                        ranking_score=1.0,
                        rank=1,
                    ),
                ),
            }

    orchestrator = RecommendationOrchestrator(
        ranking_service=MaliciousRankingService(),
    )

    with pytest.raises(
        ValueError,
        match="unapproved candidate",
    ):
        orchestrator.orchestrate(
            candidates=[approved],
            context=make_context(tenant_id),
        )
