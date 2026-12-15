
from decimal import Decimal
from uuid import uuid4

import pytest

from bamo.recommendation.business_rules import (
    PolicyValidationError,
    RecommendationPolicy,
    validate_recommendation_policy,
)


def test_validates_default_policy():
    policy = RecommendationPolicy()

    result = validate_recommendation_policy(policy)

    assert result is policy


def test_validates_price_constraints():
    policy = RecommendationPolicy(
        min_price=Decimal("10.00"),
        max_price=Decimal("500.00"),
        price_currency="USD",
    )

    assert validate_recommendation_policy(policy) is policy


def test_validates_minimum_price_without_maximum():
    policy = RecommendationPolicy(
        min_price=Decimal("10.00"),
        price_currency="EUR",
    )

    assert validate_recommendation_policy(policy) is policy


def test_validates_maximum_price_without_minimum():
    policy = RecommendationPolicy(
        max_price=Decimal("500.00"),
        price_currency="GBP",
    )

    assert validate_recommendation_policy(policy) is policy


@pytest.mark.parametrize(
    "field_name",
    ["min_price", "max_price"],
)
def test_rejects_negative_price(field_name):
    policy = RecommendationPolicy(
        **{
            field_name: Decimal("-1.00"),
            "price_currency": "USD",
        }
    )

    with pytest.raises(
        PolicyValidationError,
        match="cannot be negative",
    ):
        validate_recommendation_policy(policy)


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        Decimal("NaN"),
        Decimal("Infinity"),
    ],
)
def test_rejects_non_decimal_or_non_finite_prices(value):
    policy = RecommendationPolicy(
        min_price=value,
        price_currency="USD",
    )

    with pytest.raises(PolicyValidationError):
        validate_recommendation_policy(policy)


def test_rejects_minimum_price_greater_than_maximum():
    policy = RecommendationPolicy(
        min_price=Decimal("500.00"),
        max_price=Decimal("100.00"),
        price_currency="USD",
    )

    with pytest.raises(
        PolicyValidationError,
        match="min_price cannot be greater",
    ):
        validate_recommendation_policy(policy)


def test_rejects_price_limit_without_currency():
    policy = RecommendationPolicy(
        min_price=Decimal("10.00"),
    )

    with pytest.raises(
        PolicyValidationError,
        match="price_currency",
    ):
        validate_recommendation_policy(policy)


@pytest.mark.parametrize(
    "currency",
    ["usd", "US", "USDD", "", "123", None],
)
def test_rejects_invalid_currency_code(currency):
    policy = RecommendationPolicy(
        min_price=Decimal("10.00"),
        price_currency=currency,
    )

    with pytest.raises(
        PolicyValidationError,
        match="price_currency",
    ):
        validate_recommendation_policy(policy)


def test_rejects_currency_without_price_constraints():
    policy = RecommendationPolicy(
        price_currency="USD",
    )

    with pytest.raises(
        PolicyValidationError,
        match="without a price constraint",
    ):
        validate_recommendation_policy(policy)


def test_rejects_non_boolean_stock_policy():
    policy = RecommendationPolicy(
        exclude_out_of_stock=1,
    )

    with pytest.raises(
        PolicyValidationError,
        match="must be a boolean",
    ):
        validate_recommendation_policy(policy)


def test_validates_category_configuration():
    policy = RecommendationPolicy(
        include_categories=frozenset(
            {"Electronics", "Fashion"}
        ),
        exclude_categories=frozenset(
            {"Restricted"}
        ),
    )

    assert validate_recommendation_policy(policy) is policy


def test_rejects_category_in_both_include_and_exclude():
    policy = RecommendationPolicy(
        include_categories=frozenset({"Electronics"}),
        exclude_categories=frozenset({"electronics"}),
    )

    with pytest.raises(
        PolicyValidationError,
        match="both inclusion and exclusion",
    ):
        validate_recommendation_policy(policy)


@pytest.mark.parametrize(
    "categories",
    [
        {"Electronics"},
        frozenset({""}),
        frozenset({"  "}),
        frozenset({" Electronics"}),
    ],
)
def test_rejects_invalid_included_categories(categories):
    policy = RecommendationPolicy(
        include_categories=categories,
    )

    with pytest.raises(PolicyValidationError):
        validate_recommendation_policy(policy)


def test_rejects_invalid_excluded_categories():
    policy = RecommendationPolicy(
        exclude_categories=frozenset({" "}),
    )

    with pytest.raises(PolicyValidationError):
        validate_recommendation_policy(policy)


def test_validates_excluded_product_ids():
    product_id = uuid4()

    policy = RecommendationPolicy(
        excluded_product_ids=frozenset({product_id}),
    )

    assert validate_recommendation_policy(policy) is policy


def test_rejects_invalid_excluded_product_ids():
    policy = RecommendationPolicy(
        excluded_product_ids=frozenset({"invalid-id"}),
    )

    with pytest.raises(
        PolicyValidationError,
        match="only UUID",
    ):
        validate_recommendation_policy(policy)


def test_rejects_mutable_excluded_product_ids():
    policy = RecommendationPolicy(
        excluded_product_ids={uuid4()},
    )

    with pytest.raises(
        PolicyValidationError,
        match="must be a frozenset",
    ):
        validate_recommendation_policy(policy)


def test_rejects_wrong_policy_type():
    with pytest.raises(
        PolicyValidationError,
        match="RecommendationPolicy",
    ):
        validate_recommendation_policy({})


def test_rejects_mutable_category_configuration():
    policy = RecommendationPolicy(
        include_categories={"Electronics"},
    )

    with pytest.raises(
        PolicyValidationError,
        match="must be a frozenset",
    ):
        validate_recommendation_policy(policy)
