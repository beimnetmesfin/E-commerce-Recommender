from dataclasses import dataclass
from decimal import Decimal
from uuid import UUID


@dataclass(frozen=True, slots=True)
class RecommendationPolicy:
    """
    Configurable recommendation eligibility policy.

    A policy describes which products a tenant wants to include
    or exclude from recommendation results.

    Mandatory security rules, such as tenant ownership, are enforced
    separately and cannot be disabled through this policy.
    """

    # Inventory policy.
    exclude_out_of_stock: bool = True

    # Optional price boundaries.
    min_price: Decimal | None = None
    max_price: Decimal | None = None

    # Required when either price boundary is configured.
    price_currency: str | None = None

    # Empty inclusion set means all categories are eligible.
    include_categories: frozenset[str] = frozenset()

    # Categories in this set are excluded.
    exclude_categories: frozenset[str] = frozenset()

    # Explicit products that must not be recommended.
    excluded_product_ids: frozenset[UUID] = frozenset()