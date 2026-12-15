
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

import pytest

from bamo.recommendation.business_rules import (
    CandidateFilterResult,
    RecommendationContext,
    RecommendationPolicy,
    filter_candidates,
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


def test_returns_candidate_filter_result_for_empty_input(context):
    result = filter_candidates(
        candidates=[],
        context=context,
        policy=RecommendationPolicy(),
    )

    assert isinstance(result, CandidateFilterResult)
    assert result.eligible_candidates == ()
    assert result.excluded_candidates == ()
    assert result.total_input == 0
    assert result.total_eligible == 0
    assert result.total_excluded == 0


def test_preserves_all_eligible_candidates_and_scores(
    tenant_id,
    context,
):
    first = make_product(tenant_id)
    second = make_product(tenant_id)

    candidates = [
        (first, 0.95),
        (second, 0.82),
    ]

    result = filter_candidates(
        candidates,
        context,
        RecommendationPolicy(),
    )

    assert result.eligible_candidates == tuple(candidates)
    assert result.excluded_candidates == ()
    assert result.total_input == 2
    assert result.total_eligible == 2
    assert result.total_excluded == 0


def test_excludes_ineligible_candidates_with_reasons(
    tenant_id,
    context,
):
    eligible = make_product(tenant_id)
    inactive = make_product(tenant_id, is_active=False)
    out_of_stock = make_product(tenant_id, stock=0)

    candidates = [
        (eligible, 0.95),
        (inactive, 0.80),
        (out_of_stock, 0.70),
    ]

    result = filter_candidates(
        candidates,
        context,
        RecommendationPolicy(),
    )

    assert result.eligible_candidates == ((eligible, 0.95),)

    assert len(result.excluded_candidates) == 2

    assert result.excluded_candidates[0].product is inactive
    assert result.excluded_candidates[0].score == 0.80
    assert result.excluded_candidates[0].reasons == (
        "product_inactive",
    )

    assert result.excluded_candidates[1].product is out_of_stock
    assert result.excluded_candidates[1].score == 0.70
    assert result.excluded_candidates[1].reasons == (
        "out_of_stock",
    )

    assert result.total_input == 3
    assert result.total_eligible == 1
    assert result.total_excluded == 2


def test_preserves_candidate_order(tenant_id, context):
    products = [
        make_product(tenant_id),
        make_product(tenant_id),
        make_product(tenant_id),
    ]

    candidates = [
        (products[0], 0.40),
        (products[1], 0.90),
        (products[2], 0.70),
    ]

    result = filter_candidates(
        candidates,
        context,
        RecommendationPolicy(),
    )

    assert [
        product.id
        for product, score in result.eligible_candidates
    ] == [
        product.id for product in products
    ]

    assert [
        score for product, score in result.eligible_candidates
    ] == [0.40, 0.90, 0.70]


@pytest.mark.parametrize(
    "score",
    [
        15,
        0.95,
        None,
        Decimal("12.50"),
    ],
)
def test_preserves_different_score_types(
    tenant_id,
    context,
    score,
):
    product = make_product(tenant_id)

    result = filter_candidates(
        [(product, score)],
        context,
        RecommendationPolicy(),
    )

    filtered_product, filtered_score = result.eligible_candidates[0]

    assert filtered_product is product
    assert filtered_score is score or filtered_score == score


def test_preserves_integer_order_support_scores(
    tenant_id,
    context,
):
    first = make_product(tenant_id)
    second = make_product(tenant_id)

    candidates = [
        (first, 12),
        (second, 7),
    ]

    result = filter_candidates(
        candidates,
        context,
        RecommendationPolicy(),
    )

    assert result.eligible_candidates == tuple(candidates)
    assert [score for product, score in result.eligible_candidates] == [
        12,
        7,
    ]


def test_preserves_none_score_for_cold_start_candidates(
    tenant_id,
    context,
):
    product = make_product(tenant_id)

    result = filter_candidates(
        [(product, None)],
        context,
        RecommendationPolicy(),
    )

    assert result.eligible_candidates == ((product, None),)


def test_excludes_candidates_from_another_tenant(
    tenant_id,
    context,
):
    foreign_product = make_product(uuid4())

    result = filter_candidates(
        [(foreign_product, 0.90)],
        context,
        RecommendationPolicy(),
    )

    assert result.eligible_candidates == ()
    assert len(result.excluded_candidates) == 1
    assert result.excluded_candidates[0].reasons == (
        "tenant_mismatch",
    )


def test_applies_category_policy(
    tenant_id,
    context,
):
    electronics = make_product(
        tenant_id,
        category="Electronics",
    )
    fashion = make_product(
        tenant_id,
        category="Fashion",
    )

    policy = RecommendationPolicy(
        include_categories=frozenset({"Electronics"}),
    )

    result = filter_candidates(
        [
            (electronics, 0.95),
            (fashion, 0.80),
        ],
        context,
        policy,
    )

    assert result.eligible_candidates == ((electronics, 0.95),)
    assert result.excluded_candidates[0].reasons == (
        "category_not_included",
    )


def test_applies_price_and_currency_policy(
    tenant_id,
    context,
):
    affordable = make_product(
        tenant_id,
        price=Decimal("50.00"),
    )
    expensive = make_product(
        tenant_id,
        price=Decimal("500.00"),
    )

    policy = RecommendationPolicy(
        max_price=Decimal("100.00"),
        price_currency="USD",
    )

    result = filter_candidates(
        [
            (affordable, 0.90),
            (expensive, 0.80),
        ],
        context,
        policy,
    )

    assert result.eligible_candidates == ((affordable, 0.90),)
    assert result.excluded_candidates[0].reasons == (
        "price_above_maximum",
    )


def test_rejects_invalid_policy_before_filtering(
    tenant_id,
    context,
):
    product = make_product(tenant_id)

    invalid_policy = RecommendationPolicy(
        min_price=Decimal("200.00"),
        max_price=Decimal("100.00"),
        price_currency="USD",
    )

    from bamo.recommendation.business_rules import (
        PolicyValidationError,
    )

    with pytest.raises(PolicyValidationError):
        filter_candidates(
            [(product, 0.90)],
            context,
            invalid_policy,
        )


def test_filter_does_not_modify_original_candidate_list(
    tenant_id,
    context,
):
    product = make_product(tenant_id)
    candidates = [(product, 0.95)]
    original_candidates = candidates.copy()

    filter_candidates(
        candidates,
        context,
        RecommendationPolicy(),
    )

    assert candidates == original_candidates


def test_result_collections_are_immutable(
    tenant_id,
    context,
):
    product = make_product(tenant_id)

    result = filter_candidates(
        [(product, 0.95)],
        context,
        RecommendationPolicy(),
    )

    assert isinstance(result.eligible_candidates, tuple)
    assert isinstance(result.excluded_candidates, tuple)
