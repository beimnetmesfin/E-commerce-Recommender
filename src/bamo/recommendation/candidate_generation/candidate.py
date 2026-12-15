
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Mapping

from bamo.database.models.product import Product


class CandidateStrategy(StrEnum):
    """Identifies the strategy that generated a candidate."""

    SEMANTIC_SEARCH = "semantic_search"
    SIMILAR_PRODUCTS = "similar_products"
    PERSONALIZED = "personalized"
    TRENDING = "trending"
    FREQUENTLY_BOUGHT_TOGETHER = "frequently_bought_together"
    COLD_START = "cold_start"


class CandidateScoreType(StrEnum):
    """Describes the meaning of a candidate's raw score."""

    SIMILARITY = "similarity"
    WEIGHTED_RECENT_INTERACTION_SCORE = (
        "weighted_recent_interaction_score"
    )
    DISTINCT_ELIGIBLE_ORDER_SUPPORT = (
        "distinct_eligible_order_support"
    )
    UNSCORED = "unscored"


@dataclass(frozen=True, slots=True)
class RecommendationCandidate:
    """
    A product candidate with its originating strategy and score semantics.

    raw_score is intentionally not normalized. Different strategies produce
    different score types, and ranking is responsible for interpreting them.
    """

    product: Product
    strategy: CandidateStrategy
    raw_score: int | float | None
    score_type: CandidateScoreType
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.strategy, CandidateStrategy):
            raise ValueError("Invalid candidate strategy.")

        if not isinstance(self.score_type, CandidateScoreType):
            raise ValueError("Invalid candidate score type.")

        if (
            self.raw_score is not None
            and (
                isinstance(self.raw_score, bool)
                or not isinstance(self.raw_score, (int, float))
            )
        ):
            raise ValueError("Candidate raw score must be numeric or None.")

        object.__setattr__(
            self,
            "metadata",
            MappingProxyType(dict(self.metadata)),
        )
