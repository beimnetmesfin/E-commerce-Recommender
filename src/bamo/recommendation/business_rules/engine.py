
from dataclasses import dataclass
from typing import Sequence, TypeVar

from bamo.recommendation.business_rules.context import RecommendationContext
from bamo.recommendation.business_rules.filters import (
    CandidateFilterResult,
    filter_candidates,
)
from bamo.recommendation.business_rules.policies import RecommendationPolicy
from bamo.recommendation.candidate_generation.candidate import (
    RecommendationCandidate,
)
from bamo.database.models.product import Product


ScoreT = TypeVar("ScoreT")


@dataclass(frozen=True, slots=True)
class BusinessRulesResult:
    """Result of applying business rules to recommendation candidates."""

    candidates: CandidateFilterResult

    @property
    def eligible_candidates(self):
        return self.candidates.eligible_candidates

    @property
    def excluded_candidates(self):
        return self.candidates.excluded_candidates

    @property
    def total_input(self) -> int:
        return self.candidates.total_input

    @property
    def total_eligible(self) -> int:
        return self.candidates.total_eligible

    @property
    def total_excluded(self) -> int:
        return self.candidates.total_excluded


class BusinessRulesEngine:
    """Coordinates shared policy validation and candidate filtering."""

    def apply(
        self,
        candidates: Sequence[
            tuple[Product, ScoreT] | RecommendationCandidate
        ],
        context: RecommendationContext,
        policy: RecommendationPolicy,
    ) -> BusinessRulesResult:
        """
        Apply shared business policies to recommendation candidates.

        Candidate strategy metadata, scores, ordering, and exclusion
        explanations are preserved.
        """
        filtered = filter_candidates(
            candidates=candidates,
            context=context,
            policy=policy,
        )

        return BusinessRulesResult(candidates=filtered)
