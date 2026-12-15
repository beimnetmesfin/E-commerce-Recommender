
import re
from decimal import Decimal
from uuid import UUID

from bamo.recommendation.business_rules.policies import (
    RecommendationPolicy,
)


class PolicyValidationError(ValueError):
    """Raised when a recommendation policy contains invalid settings."""


def _validate_price(
    value: Decimal | None,
    field_name: str,
) -> None:
    if value is None:
        return

    if not isinstance(value, Decimal):
        raise PolicyValidationError(
            f"{field_name} must be a Decimal or None."
        )

    if not value.is_finite():
        raise PolicyValidationError(
            f"{field_name} must be a finite number."
        )

    if value < Decimal("0"):
        raise PolicyValidationError(
            f"{field_name} cannot be negative."
        )


def _validate_categories(
    categories: frozenset[str],
    field_name: str,
) -> None:
    if not isinstance(categories, frozenset):
        raise PolicyValidationError(
            f"{field_name} must be a frozenset."
        )

    for category in categories:
        if (
            not isinstance(category, str)
            or not category.strip()
            or category != category.strip()
        ):
            raise PolicyValidationError(
                f"{field_name} must contain non-empty, "
                "trimmed strings."
            )


def validate_recommendation_policy(
    policy: RecommendationPolicy,
) -> RecommendationPolicy:
    """
    Validate a recommendation policy before it is used.

    Returns the same policy instance when valid.

    This validator checks configuration correctness. Mandatory
    tenant isolation and product eligibility are enforced separately.
    """

    if not isinstance(policy, RecommendationPolicy):
        raise PolicyValidationError(
            "policy must be a RecommendationPolicy instance."
        )

    if not isinstance(policy.exclude_out_of_stock, bool):
        raise PolicyValidationError(
            "exclude_out_of_stock must be a boolean."
        )

    _validate_price(policy.min_price, "min_price")
    _validate_price(policy.max_price, "max_price")

    if (
        policy.min_price is not None
        and policy.max_price is not None
        and policy.min_price > policy.max_price
    ):
        raise PolicyValidationError(
            "min_price cannot be greater than max_price."
        )

    has_price_constraints = (
        policy.min_price is not None
        or policy.max_price is not None
    )

    if has_price_constraints:
        if (
            not isinstance(policy.price_currency, str)
            or re.fullmatch(r"[A-Z]{3}", policy.price_currency) is None
        ):
            raise PolicyValidationError(
                "price_currency must be a three-letter "
                "uppercase currency code when price limits are configured."
            )
    elif policy.price_currency is not None:
        raise PolicyValidationError(
            "price_currency cannot be set without a price constraint."
        )

    _validate_categories(
        policy.include_categories,
        "include_categories",
    )

    _validate_categories(
        policy.exclude_categories,
        "exclude_categories",
    )

    normalized_included = {
        category.casefold()
        for category in policy.include_categories
    }

    normalized_excluded = {
        category.casefold()
        for category in policy.exclude_categories
    }

    if normalized_included & normalized_excluded:
        raise PolicyValidationError(
            "A category cannot appear in both inclusion "
            "and exclusion sets."
        )

    if not isinstance(policy.excluded_product_ids, frozenset):
        raise PolicyValidationError(
            "excluded_product_ids must be a frozenset."
        )

    if any(
        not isinstance(product_id, UUID)
        for product_id in policy.excluded_product_ids
    ):
        raise PolicyValidationError(
            "excluded_product_ids must contain only UUID values."
        )

    return policy
