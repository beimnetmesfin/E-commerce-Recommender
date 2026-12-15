
from dataclasses import dataclass

from bamo.database.models.product import Product
from bamo.recommendation.business_rules.context import (
    RecommendationContext,
)
from bamo.recommendation.business_rules.policies import (
    RecommendationPolicy,
)


@dataclass(frozen=True, slots=True)
class EligibilityResult:
    """Result of evaluating a product against recommendation rules."""

    eligible: bool
    reasons: tuple[str, ...] = ()


def evaluate_product_eligibility(
    product: Product,
    context: RecommendationContext,
    policy: RecommendationPolicy,
) -> EligibilityResult:
    """
    Evaluate whether a product is eligible for recommendation.

    This function assumes that the supplied policy has already passed
    validate_recommendation_policy().

    Multiple exclusion reasons may be returned for one product.
    """

    reasons: list[str] = []

    # Mandatory tenant isolation.
    if product.tenant_id != context.tenant_id:
        reasons.append("tenant_mismatch")

    # Never recommend the reference product itself.
    if (
        context.reference_product_id is not None
        and product.id == context.reference_product_id
    ):
        reasons.append("reference_product")

    # Mandatory active-product requirement.
    if not product.is_active:
        reasons.append("product_inactive")

    # Inventory policy.
    if policy.exclude_out_of_stock and product.stock <= 0:
        reasons.append("out_of_stock")

    # Explicit product exclusions.
    if product.id in policy.excluded_product_ids:
        reasons.append("product_excluded")

    # Category eligibility.
    category = (
        product.category.strip().casefold()
        if isinstance(product.category, str)
        else None
    )

    included_categories = {
        value.casefold()
        for value in policy.include_categories
    }

    excluded_categories = {
        value.casefold()
        for value in policy.exclude_categories
    }

    if included_categories:
        if category not in included_categories:
            reasons.append("category_not_included")

    if category is not None and category in excluded_categories:
        reasons.append("category_excluded")

    # Price eligibility.
    has_price_constraints = (
        policy.min_price is not None
        or policy.max_price is not None
    )

    if has_price_constraints:
        product_currency = (
            product.currency.upper()
            if isinstance(product.currency, str)
            else None
        )

        if product_currency != policy.price_currency:
            reasons.append("currency_mismatch")
        else:
            product_price = product.price

            if (
                policy.min_price is not None
                and product_price < policy.min_price
            ):
                reasons.append("price_below_minimum")

            if (
                policy.max_price is not None
                and product_price > policy.max_price
            ):
                reasons.append("price_above_maximum")

    return EligibilityResult(
        eligible=not reasons,
        reasons=tuple(reasons),
    )
