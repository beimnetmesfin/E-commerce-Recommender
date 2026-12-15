
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

from bamo.recommendation.business_rules import (
    RecommendationContext,
    RecommendationPolicy,
    evaluate_product_eligibility,
    filter_candidates,
)
from bamo.recommendation.candidate_generation.candidate import (
    CandidateScoreType,
    CandidateStrategy,
    RecommendationCandidate,
)


def make_product(tenant_id):
    return SimpleNamespace(
        id=uuid4(),
        tenant_id=tenant_id,
        is_active=True,
        stock=10,
        price=Decimal("100.00"),
        currency="USD",
        category="Electronics",
    )


def make_context(tenant_id, reference_product_id=None):
    return RecommendationContext(
        tenant_id=tenant_id,
        reference_product_id=reference_product_id,
    )


def test_reference_product_is_ineligible():
    tenant_id = uuid4()
    product = make_product(tenant_id)

    context = make_context(
        tenant_id,
        reference_product_id=product.id,
    )

    result = evaluate_product_eligibility(
        product=product,
        context=context,
        policy=RecommendationPolicy(),
    )

    assert result.eligible is False
    assert result.reasons == ("reference_product",)


def test_other_products_remain_eligible():
    tenant_id = uuid4()
    reference_product = make_product(tenant_id)
    recommended_product = make_product(tenant_id)

    context = make_context(
        tenant_id,
        reference_product_id=reference_product.id,
    )

    result = evaluate_product_eligibility(
        product=recommended_product,
        context=context,
        policy=RecommendationPolicy(),
    )

    assert result.eligible is True
    assert result.reasons == ()


def test_legacy_filter_excludes_reference_product():
    tenant_id = uuid4()
    reference_product = make_product(tenant_id)
    recommended_product = make_product(tenant_id)

    context = make_context(
        tenant_id,
        reference_product_id=reference_product.id,
    )

    candidates = [
        (reference_product, 0.99),
        (recommended_product, 0.85),
    ]

    result = filter_candidates(
        candidates=candidates,
        context=context,
        policy=RecommendationPolicy(),
    )

    assert result.total_input == 2
    assert result.total_eligible == 1
    assert result.total_excluded == 1

    assert result.eligible_candidates == (
        (recommended_product, 0.85),
    )

    excluded = result.excluded_candidates[0]

    assert excluded.product is reference_product
    assert excluded.score == 0.99
    assert excluded.reasons == ("reference_product",)


def test_metadata_candidate_exclusion_preserves_candidate():
    tenant_id = uuid4()
    reference_product = make_product(tenant_id)

    candidate = RecommendationCandidate(
        product=reference_product,
        strategy=CandidateStrategy.TRENDING,
        raw_score=25,
        score_type=(
            CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE
        ),
        metadata={
            "time_window": "7_days",
            "event_count": 25,
        },
    )

    context = make_context(
        tenant_id,
        reference_product_id=reference_product.id,
    )

    result = filter_candidates(
        candidates=[candidate],
        context=context,
        policy=RecommendationPolicy(),
    )

    assert result.total_eligible == 0
    assert result.total_excluded == 1

    excluded = result.excluded_candidates[0]

    assert excluded.candidate is candidate
    assert excluded.product is reference_product
    assert excluded.score == 25
    assert excluded.reasons == ("reference_product",)

    assert candidate.strategy == CandidateStrategy.TRENDING
    assert candidate.metadata == {
        "time_window": "7_days",
        "event_count": 25,
    }


def test_reference_product_is_not_excluded_when_context_has_none():
    tenant_id = uuid4()
    product = make_product(tenant_id)

    context = make_context(tenant_id)

    result = filter_candidates(
        candidates=[(product, 0.90)],
        context=context,
        policy=RecommendationPolicy(),
    )

    assert result.total_eligible == 1
    assert result.total_excluded == 0
    assert result.eligible_candidates == ((product, 0.90),)
