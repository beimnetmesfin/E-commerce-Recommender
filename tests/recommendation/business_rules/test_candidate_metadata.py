
from types import SimpleNamespace
from uuid import uuid4

from bamo.recommendation.business_rules import (
    BusinessRulesEngine,
    RecommendationContext,
    get_default_recommendation_policy,
    filter_candidates,
)
from bamo.recommendation.candidate_generation.candidate import (
    CandidateScoreType,
    CandidateStrategy,
    RecommendationCandidate,
)


def make_product(
    tenant_id=None,
    is_active=True,
    stock=10,
):
    return SimpleNamespace(
        id=uuid4(),
        tenant_id=tenant_id or uuid4(),
        is_active=is_active,
        stock=stock,
        category="Electronics",
        currency="ETB",
        price=100,
    )


def make_candidate(
    product,
    strategy=CandidateStrategy.TRENDING,
    raw_score=25,
    score_type=CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE,
    metadata=None,
):
    return RecommendationCandidate(
        product=product,
        strategy=strategy,
        raw_score=raw_score,
        score_type=score_type,
        metadata=metadata or {
            "time_window": "7_days",
            "event_count": 25,
        },
    )


def make_context(tenant_id):
    return RecommendationContext(tenant_id=tenant_id)


def test_eligible_candidate_preserves_original_object():
    tenant_id = uuid4()
    product = make_product(tenant_id=tenant_id)
    candidate = make_candidate(product)

    result = filter_candidates(
        candidates=[candidate],
        context=make_context(tenant_id),
        policy=get_default_recommendation_policy(),
    )

    assert result.total_eligible == 1
    assert result.total_excluded == 0
    assert result.eligible_candidates[0] is candidate


def test_eligible_candidate_preserves_strategy_and_score():
    tenant_id = uuid4()
    product = make_product(tenant_id=tenant_id)

    candidate = make_candidate(
        product=product,
        strategy=CandidateStrategy.TRENDING,
        raw_score=25,
        score_type=(
            CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE
        ),
    )

    result = filter_candidates(
        candidates=[candidate],
        context=make_context(tenant_id),
        policy=get_default_recommendation_policy(),
    )

    returned = result.eligible_candidates[0]

    assert returned.strategy == CandidateStrategy.TRENDING
    assert returned.raw_score == 25
    assert (
        returned.score_type
        == CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE
    )


def test_eligible_candidate_preserves_metadata():
    tenant_id = uuid4()
    product = make_product(tenant_id=tenant_id)

    metadata = {
        "time_window": "7_days",
        "event_count": 25,
        "source": "analytics",
    }

    candidate = make_candidate(
        product=product,
        metadata=metadata,
    )

    result = filter_candidates(
        candidates=[candidate],
        context=make_context(tenant_id),
        policy=get_default_recommendation_policy(),
    )

    returned = result.eligible_candidates[0]

    assert returned.metadata == metadata
    assert returned.metadata is candidate.metadata


def test_excluded_candidate_preserves_original_candidate_and_reasons():
    tenant_id = uuid4()
    product = make_product(tenant_id=uuid4(), is_active=True)

    candidate = make_candidate(
        product=product,
        strategy=CandidateStrategy.PERSONALIZED,
        raw_score=0.91,
        score_type=CandidateScoreType.SIMILARITY,
        metadata={
            "customer_signal": "purchase_history",
            "similarity_source": "embedding",
        },
    )

    result = filter_candidates(
        candidates=[candidate],
        context=make_context(tenant_id),
        policy=get_default_recommendation_policy(),
    )

    excluded = result.excluded_candidates[0]

    assert result.total_excluded == 1
    assert excluded.candidate is candidate
    assert excluded.product is product
    assert excluded.score == 0.91
    assert "tenant_mismatch" in excluded.reasons
    assert excluded.candidate.strategy == CandidateStrategy.PERSONALIZED
    assert excluded.candidate.metadata == {
        "customer_signal": "purchase_history",
        "similarity_source": "embedding",
    }


def test_mixed_legacy_and_metadata_candidates_are_supported():
    tenant_id = uuid4()

    first_product = make_product(tenant_id=tenant_id)
    second_product = make_product(tenant_id=tenant_id)

    legacy_candidate = (first_product, 0.85)

    metadata_candidate = make_candidate(
        product=second_product,
        strategy=CandidateStrategy.FREQUENTLY_BOUGHT_TOGETHER,
        raw_score=8,
        score_type=(
            CandidateScoreType.DISTINCT_ELIGIBLE_ORDER_SUPPORT
        ),
        metadata={"order_support": 8},
    )

    result = filter_candidates(
        candidates=[
            legacy_candidate,
            metadata_candidate,
        ],
        context=make_context(tenant_id),
        policy=get_default_recommendation_policy(),
    )

    assert result.total_input == 2
    assert result.total_eligible == 2

    assert result.eligible_candidates[0] == legacy_candidate
    assert result.eligible_candidates[1] is metadata_candidate


def test_candidate_order_is_preserved():
    tenant_id = uuid4()

    candidates = [
        make_candidate(
            make_product(tenant_id=tenant_id),
            strategy=CandidateStrategy.TRENDING,
        ),
        make_candidate(
            make_product(tenant_id=tenant_id),
            strategy=CandidateStrategy.PERSONALIZED,
            raw_score=0.95,
            score_type=CandidateScoreType.SIMILARITY,
        ),
        make_candidate(
            make_product(tenant_id=tenant_id),
            strategy=CandidateStrategy.COLD_START,
            raw_score=None,
            score_type=CandidateScoreType.UNSCORED,
            metadata={"origin": "catalog_fallback"},
        ),
    ]

    result = filter_candidates(
        candidates=candidates,
        context=make_context(tenant_id),
        policy=get_default_recommendation_policy(),
    )

    assert len(result.eligible_candidates) == 3

    for original, returned in zip(
        candidates,
        result.eligible_candidates,
        strict=True,
    ):
        assert returned is original


def test_business_rules_engine_preserves_candidate_metadata():
    tenant_id = uuid4()
    product = make_product(tenant_id=tenant_id)

    candidate = make_candidate(
        product=product,
        strategy=CandidateStrategy.SEMANTIC_SEARCH,
        raw_score=0.97,
        score_type=CandidateScoreType.SIMILARITY,
        metadata={
            "query": "wireless headphones",
            "embedding_model": "paraphrase-multilingual-MiniLM-L12-v2",
        },
    )

    engine = BusinessRulesEngine()

    result = engine.apply(
        candidates=[candidate],
        context=make_context(tenant_id),
        policy=get_default_recommendation_policy(),
    )

    returned = result.eligible_candidates[0]

    assert returned is candidate
    assert returned.strategy == CandidateStrategy.SEMANTIC_SEARCH
    assert returned.raw_score == 0.97
    assert returned.score_type == CandidateScoreType.SIMILARITY
    assert returned.metadata == candidate.metadata
