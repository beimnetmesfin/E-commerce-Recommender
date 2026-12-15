
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

import pytest

from bamo.recommendation.business_rules import (
    RecommendationContext,
    RecommendationPolicy,
    evaluate_product_eligibility,
    validate_recommendation_policy,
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
def product(tenant_id):
    return SimpleNamespace(
        id=uuid4(),
        tenant_id=tenant_id,
        is_active=True,
        stock=10,
        price=Decimal("100.00"),
        currency="USD",
        category="Electronics",
    )


def evaluate(product, context, policy=None):
    policy = policy or RecommendationPolicy()

    validate_recommendation_policy(policy)

    return evaluate_product_eligibility(
        product=product,
        context=context,
        policy=policy,
    )


def test_accepts_eligible_product(product, context):
    result = evaluate(product, context)

    assert result.eligible is True
    assert result.reasons == ()


def test_rejects_product_from_another_tenant(product, context):
    product.tenant_id = uuid4()

    result = evaluate(product, context)

    assert result.eligible is False
    assert "tenant_mismatch" in result.reasons


def test_rejects_inactive_product(product, context):
    product.is_active = False

    result = evaluate(product, context)

    assert result.eligible is False
    assert "product_inactive" in result.reasons


@pytest.mark.parametrize("stock", [0, -1])
def test_rejects_out_of_stock_product(product, context, stock):
    product.stock = stock

    result = evaluate(
        product,
        context,
        RecommendationPolicy(
            exclude_out_of_stock=True,
        ),
    )

    assert result.eligible is False
    assert "out_of_stock" in result.reasons


def test_allows_out_of_stock_when_policy_permits(product, context):
    product.stock = 0

    result = evaluate(
        product,
        context,
        RecommendationPolicy(
            exclude_out_of_stock=False,
        ),
    )

    assert result.eligible is True
    assert result.reasons == ()


def test_rejects_explicitly_excluded_product(product, context):
    policy = RecommendationPolicy(
        excluded_product_ids=frozenset({product.id}),
    )

    result = evaluate(product, context, policy)

    assert result.eligible is False
    assert "product_excluded" in result.reasons


def test_accepts_product_in_included_category(product, context):
    policy = RecommendationPolicy(
        include_categories=frozenset(
            {"Electronics", "Fashion"}
        ),
    )

    result = evaluate(product, context, policy)

    assert result.eligible is True


def test_category_matching_is_case_insensitive(product, context):
    product.category = "electronics"

    policy = RecommendationPolicy(
        include_categories=frozenset({"Electronics"}),
    )

    result = evaluate(product, context, policy)

    assert result.eligible is True


def test_rejects_product_outside_included_categories(
    product,
    context,
):
    policy = RecommendationPolicy(
        include_categories=frozenset({"Fashion"}),
    )

    result = evaluate(product, context, policy)

    assert result.eligible is False
    assert "category_not_included" in result.reasons


def test_rejects_excluded_category(product, context):
    policy = RecommendationPolicy(
        exclude_categories=frozenset({"Electronics"}),
    )

    result = evaluate(product, context, policy)

    assert result.eligible is False
    assert "category_excluded" in result.reasons


def test_rejects_product_without_category_when_inclusion_required(
    product,
    context,
):
    product.category = None

    policy = RecommendationPolicy(
        include_categories=frozenset({"Electronics"}),
    )

    result = evaluate(product, context, policy)

    assert result.eligible is False
    assert "category_not_included" in result.reasons


def test_accepts_product_without_category_when_no_inclusion_required(
    product,
    context,
):
    product.category = None

    result = evaluate(product, context)

    assert result.eligible is True


def test_accepts_product_at_price_boundaries(product, context):
    policy = RecommendationPolicy(
        min_price=Decimal("100.00"),
        max_price=Decimal("100.00"),
        price_currency="USD",
    )

    result = evaluate(product, context, policy)

    assert result.eligible is True


def test_rejects_price_below_minimum(product, context):
    product.price = Decimal("50.00")

    policy = RecommendationPolicy(
        min_price=Decimal("100.00"),
        price_currency="USD",
    )

    result = evaluate(product, context, policy)

    assert result.eligible is False
    assert "price_below_minimum" in result.reasons


def test_rejects_price_above_maximum(product, context):
    product.price = Decimal("600.00")

    policy = RecommendationPolicy(
        max_price=Decimal("500.00"),
        price_currency="USD",
    )

    result = evaluate(product, context, policy)

    assert result.eligible is False
    assert "price_above_maximum" in result.reasons


def test_rejects_currency_mismatch(product, context):
    product.currency = "EUR"

    policy = RecommendationPolicy(
        min_price=Decimal("10.00"),
        price_currency="USD",
    )

    result = evaluate(product, context, policy)

    assert result.eligible is False
    assert "currency_mismatch" in result.reasons


def test_currency_comparison_is_case_insensitive(product, context):
    product.currency = "usd"

    policy = RecommendationPolicy(
        min_price=Decimal("10.00"),
        price_currency="USD",
    )

    result = evaluate(product, context, policy)

    assert result.eligible is True


def test_returns_multiple_exclusion_reasons(product, context):
    product.tenant_id = uuid4()
    product.is_active = False
    product.stock = 0
    product.price = Decimal("5.00")
    product.category = "Restricted"

    policy = RecommendationPolicy(
        exclude_out_of_stock=True,
        min_price=Decimal("10.00"),
        price_currency="USD",
        exclude_categories=frozenset({"Restricted"}),
        excluded_product_ids=frozenset({product.id}),
    )

    result = evaluate(product, context, policy)

    assert result.eligible is False
    assert result.reasons == (
        "tenant_mismatch",
        "product_inactive",
        "out_of_stock",
        "product_excluded",
        "category_excluded",
        "price_below_minimum",
    )


def test_price_currency_mismatch_does_not_compare_prices(
    product,
    context,
):
    product.currency = "EUR"
    product.price = Decimal("5.00")

    policy = RecommendationPolicy(
        min_price=Decimal("100.00"),
        price_currency="USD",
    )

    result = evaluate(product, context, policy)

    assert "currency_mismatch" in result.reasons
    assert "price_below_minimum" not in result.reasons
