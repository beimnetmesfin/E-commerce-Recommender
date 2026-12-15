from collections import defaultdict
from typing import Sequence

from bamo.recommendation.orchestration.schemas import FusedCandidate


def apply_category_diversity(
    candidates: Sequence[FusedCandidate],
    top_k: int,
    max_per_category: int | None,
) -> tuple[FusedCandidate, ...]:
    """
    Apply category limits while preserving the original fused ordering.

    Products without a category are treated as independent categories.
    A second pass fills remaining positions when category limits prevent
    the first pass from reaching top_k.
    """

    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    if (
        max_per_category is not None
        and (
            isinstance(max_per_category, bool)
            or not isinstance(max_per_category, int)
            or max_per_category < 1
        )
    ):
        raise ValueError(
            "max_per_category must be a positive integer or None."
        )

    if max_per_category is None:
        return tuple(candidates[:top_k])

    category_counts = defaultdict(int)
    selected = []
    deferred = []

    for item in candidates:
        category = item.candidate.product.category

        if isinstance(category, str) and category.strip():
            category_key = category.strip().casefold()
        else:
            category_key = f"__uncategorized__:{item.candidate.product.id}"

        if category_counts[category_key] < max_per_category:
            selected.append(item)
            category_counts[category_key] += 1
        else:
            deferred.append(item)

        if len(selected) == top_k:
            return tuple(selected)

    # Second pass: fill remaining slots without applying category limits.
    remaining = top_k - len(selected)

    selected.extend(deferred[:remaining])

    return tuple(selected)