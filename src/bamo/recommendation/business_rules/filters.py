from dataclasses import dataclass
from typing import Generic, Sequence, TypeVar

from bamo.database.models.product import Product
from bamo.recommendation.business_rules.context import RecommendationContext
from bamo.recommendation.business_rules.eligibility import (
    _evaluate_product_eligibility,
    _normalize_policy_categories,
)
from bamo.recommendation.business_rules.policies import RecommendationPolicy
from bamo.recommendation.business_rules.validators import (
    validate_recommendation_policy,
)
from bamo.recommendation.candidate_generation.candidate import (
    RecommendationCandidate,
)


ScoreT = TypeVar("ScoreT")


@dataclass(frozen=True, slots=True)
class ExcludedCandidate(Generic[ScoreT]):
    """A candidate excluded by business rules."""

    product: Product
    score: ScoreT
    reasons: tuple[str, ...]
    candidate: RecommendationCandidate | None = None


@dataclass(frozen=True, slots=True)
class CandidateFilterResult(Generic[ScoreT]):
    """Results of filtering recommendation candidates."""

    eligible_candidates: tuple[
        tuple[Product, ScoreT] | RecommendationCandidate, ...
    ]
    excluded_candidates: tuple[ExcludedCandidate[ScoreT], ...]

    @property
    def total_input(self) -> int:
        return len(self.eligible_candidates) + len(self.excluded_candidates)

    @property
    def total_eligible(self) -> int:
        return len(self.eligible_candidates)

    @property
    def total_excluded(self) -> int:
        return len(self.excluded_candidates)


def filter_candidates(
    candidates: Sequence[
        tuple[Product, ScoreT] | RecommendationCandidate
    ],
    context: RecommendationContext,
    policy: RecommendationPolicy,
) -> CandidateFilterResult[ScoreT]:
    """
    Filter legacy tuples and metadata-aware candidates using shared policies.

    Legacy tuples retain their original output format. Metadata-aware
    candidates retain their complete candidate object and strategy metadata.
    Candidate scores are treated as opaque data and are never modified.
    """
    validate_recommendation_policy(policy)

    # Normalize policy categories once for this entire filtering operation.
    included_categories, excluded_categories = (
        _normalize_policy_categories(policy)
    )

    eligible: list[tuple[Product, ScoreT] | RecommendationCandidate] = []
    excluded: list[ExcludedCandidate[ScoreT]] = []

    for candidate_input in candidates:
        if isinstance(candidate_input, RecommendationCandidate):
            product = candidate_input.product
            score = candidate_input.raw_score
            metadata_candidate = candidate_input
        else:
            product, score = candidate_input
            metadata_candidate = None

        result = _evaluate_product_eligibility(
            product=product,
            context=context,
            policy=policy,
            included_categories=included_categories,
            excluded_categories=excluded_categories,
        )

        if result.eligible:
            if metadata_candidate is not None:
                eligible.append(metadata_candidate)
            else:
                eligible.append((product, score))
        else:
            excluded.append(
                ExcludedCandidate(
                    product=product,
                    score=score,
                    reasons=result.reasons,
                    candidate=metadata_candidate,
                )
            )

    return CandidateFilterResult(
        eligible_candidates=tuple(eligible),
        excluded_candidates=tuple(excluded),
    )
