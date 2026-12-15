
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

import pytest

from bamo.recommendation.business_rules import (
    BusinessRulesEngine,
    RecommendationContext,
    RecommendationPolicy,
    PolicyValidationError,
)


@pytest.fixture
def tenant_id():
    return uuid4()


@pytest.fixture
def context(tenant_id):
    return RecommendationContext(
        tenant_id=tenant_id,
        customer_id=uuid4(),
        strategy="personalized",
    )


@pytest.fixture
def engine():
    return BusinessRulesEngine()


def make_product(tenant_id, **overrides):
    values = {
        "id": uuid4(),
        "tenant_id": tenant_id,
        "is_active": True,
        "stock": 10,
        "price": Decimal("100.00"),
        "currency": "USD",
        "category": "Electronics",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_engine_accepts_eligible_candidates(
    engine,
    tenant_id,
    context,
):
    product = make_product(tenant_id)

    result = engine.apply(
        candidates=[(product, 0.95)],
        context=context,
        policy=RecommendationPolicy(),
    )

    assert result.total_input == 1
    assert result.total_eligible == 1
    assert result.total_excluded == 0
    assert result.eligible_candidates == ((product, 0.95),)
    assert result.excluded_candidates == ()


def test_engine_excludes_ineligible_candidates(
    engine,
    tenant_id,
    context,
):
    eligible = make_product(tenant_id)
    inactive = make_product(tenant_id, is_active=False)

    result = engine.apply(
        candidates=[
            (eligible, 0.95),
            (inactive, 0.80),
        ],
        context=context,
        policy=RecommendationPolicy(),
    )

    assert result.eligible_candidates == ((eligible, 0.95),)
    assert result.total_excluded == 1
    assert result.excluded_candidates[0].product is inactive
    assert result.excluded_candidates[0].reasons == (
        "product_inactive",
    )


def test_engine_enforces_tenant_isolation(
    engine,
    tenant_id,
    context,
):
    foreign_product = make_product(uuid4())

    result = engine.apply(
        candidates=[(foreign_product, 0.90)],
        context=context,
        policy=RecommendationPolicy(),
    )

    assert result.eligible_candidates == ()
    assert result.total_excluded == 1
    assert result.excluded_candidates[0].reasons == (
        "tenant_mismatch",
    )


def test_engine_preserves_candidate_order_and_scores(
    engine,
    tenant_id,
    context,
):
    products = [
        make_product(tenant_id),
        make_product(tenant_id),
        make_product(tenant_id),
    ]

    candidates = [
        (products[0], 12),
        (products[1], 7),
        (products[2], None),
    ]

    result = engine.apply(
        candidates=candidates,
        context=context,
        policy=RecommendationPolicy(),
    )

    assert result.eligible_candidates == tuple(candidates)


def test_engine_supports_empty_candidates(
    engine,
    context,
):
    result = engine.apply(
        candidates=[],
        context=context,
        policy=RecommendationPolicy(),
    )

    assert result.total_input == 0
    assert result.total_eligible == 0
    assert result.total_excluded == 0


def test_engine_rejects_invalid_policy(
    engine,
    tenant_id,
    context,
):
    product = make_product(tenant_id)

    invalid_policy = RecommendationPolicy(
        min_price=Decimal("200.00"),
        max_price=Decimal("100.00"),
        price_currency="USD",
    )

    with pytest.raises(PolicyValidationError):
        engine.apply(
            candidates=[(product, 0.90)],
            context=context,
            policy=invalid_policy,
        )


def test_engine_does_not_modify_original_candidates(
    engine,
    tenant_id,
    context,
):
    product = make_product(tenant_id)
    candidates = [(product, 0.95)]
    original = candidates.copy()

    engine.apply(
        candidates=candidates,
        context=context,
        policy=RecommendationPolicy(),
    )

    assert candidates == original
