from dataclasses import FrozenInstanceError
from decimal import Decimal
from uuid import uuid4

import pytest

from bamo.recommendation.business_rules.context import (
    RecommendationContext,
)
from bamo.recommendation.business_rules.defaults import (
    DEFAULT_RECOMMENDATION_POLICY,
    get_default_recommendation_policy,
)
from bamo.recommendation.business_rules.policies import (
    RecommendationPolicy,
)


def test_creates_recommendation_context():
    tenant_id = uuid4()
    customer_id = uuid4()
    product_id = uuid4()
    request_id = uuid4()

    context = RecommendationContext(
        tenant_id=tenant_id,
        customer_id=customer_id,
        session_id="session-123",
        strategy="personalized",
        reference_product_id=product_id,
        request_id=request_id,
    )

    assert context.tenant_id == tenant_id
    assert context.customer_id == customer_id
    assert context.session_id == "session-123"
    assert context.strategy == "personalized"
    assert context.reference_product_id == product_id
    assert context.request_id == request_id


def test_creates_context_without_optional_fields():
    context = RecommendationContext(
        tenant_id=uuid4(),
    )

    assert context.customer_id is None
    assert context.session_id is None
    assert context.strategy is None
    assert context.reference_product_id is None
    assert context.request_id is None


def test_rejects_invalid_tenant_id():
    with pytest.raises(ValueError, match="tenant_id"):
        RecommendationContext(
            tenant_id="invalid-tenant",
        )


@pytest.mark.parametrize(
    "field_name",
    [
        "customer_id",
        "reference_product_id",
        "request_id",
    ],
)
def test_rejects_invalid_optional_uuid_fields(field_name):
    with pytest.raises(ValueError, match=field_name):
        RecommendationContext(
            tenant_id=uuid4(),
            **{field_name: "invalid-id"},
        )


@pytest.mark.parametrize(
    "field_name",
    ["session_id", "strategy"],
)
def test_rejects_empty_optional_strings(field_name):
    with pytest.raises(ValueError, match=field_name):
        RecommendationContext(
            tenant_id=uuid4(),
            **{field_name: "   "},
        )


def test_recommendation_policy_uses_safe_defaults():
    policy = RecommendationPolicy()

    assert policy.exclude_out_of_stock is True
    assert policy.min_price is None
    assert policy.max_price is None
    assert policy.price_currency is None
    assert policy.include_categories == frozenset()
    assert policy.exclude_categories == frozenset()
    assert policy.excluded_product_ids == frozenset()


def test_recommendation_policy_supports_tenant_configuration():
    product_id = uuid4()

    policy = RecommendationPolicy(
        exclude_out_of_stock=False,
        min_price=Decimal("10.00"),
        max_price=Decimal("500.00"),
        price_currency="USD",
        include_categories=frozenset({"Electronics", "Fashion"}),
        exclude_categories=frozenset({"Restricted"}),
        excluded_product_ids=frozenset({product_id}),
    )

    assert policy.exclude_out_of_stock is False
    assert policy.min_price == Decimal("10.00")
    assert policy.max_price == Decimal("500.00")
    assert policy.price_currency == "USD"
    assert "Electronics" in policy.include_categories
    assert "Restricted" in policy.exclude_categories
    assert product_id in policy.excluded_product_ids


def test_default_policy_is_shared_and_immutable():
    first = get_default_recommendation_policy()
    second = get_default_recommendation_policy()

    assert first is second
    assert first is DEFAULT_RECOMMENDATION_POLICY

    with pytest.raises(FrozenInstanceError):
        first.exclude_out_of_stock = False