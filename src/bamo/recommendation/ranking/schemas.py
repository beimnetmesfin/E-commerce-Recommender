
from dataclasses import dataclass

from bamo.recommendation.candidate_generation.candidate import (
    RecommendationCandidate,
)


@dataclass(frozen=True, slots=True)
class RankedCandidate:
    """A candidate with its strategy-specific ranking result."""

    candidate: RecommendationCandidate
    ranking_score: float
    rank: int

    def __post_init__(self) -> None:
        if not 0.0 <= self.ranking_score <= 1.0:
            raise ValueError("Ranking score must be between 0 and 1.")

        if self.rank < 1:
            raise ValueError("Rank must be greater than or equal to 1.")
