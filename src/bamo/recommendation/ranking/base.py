
from abc import ABC, abstractmethod
from math import isfinite
from typing import Sequence

from bamo.recommendation.candidate_generation.candidate import (
    CandidateScoreType,
    CandidateStrategy,
    RecommendationCandidate,
)
from bamo.recommendation.ranking.schemas import RankedCandidate


class BaseStrategyRanker(ABC):
    """Shared framework for strategy-specific candidate rankers."""

    strategy: CandidateStrategy
    score_type: CandidateScoreType

    def rank(
        self,
        candidates: Sequence[RecommendationCandidate],
    ) -> tuple[RankedCandidate, ...]:
        if not candidates:
            return ()

        raw_scores: list[float] = []

        for candidate in candidates:
            if not isinstance(candidate, RecommendationCandidate):
                raise ValueError(
                    "Ranking accepts RecommendationCandidate objects only."
                )

            if candidate.strategy != self.strategy:
                raise ValueError(
                    f"{self.strategy.value} ranker received "
                    f"{candidate.strategy.value} candidate."
                )

            if candidate.score_type != self.score_type:
                raise ValueError(
                    f"{self.strategy.value} ranker expected "
                    f"{self.score_type.value} scores."
                )

            score = self.get_ranking_signal(candidate)

            if not isfinite(score):
                raise ValueError("Ranking signals must be finite.")

            raw_scores.append(score)

        normalized_scores = self.normalize_scores(raw_scores)

        ranked = [
            RankedCandidate(
                candidate=candidate,
                ranking_score=normalized_scores[index],
                rank=0 + index + 1,
            )
            for index, candidate in enumerate(candidates)
        ]

        ranked = sorted(
            ranked,
            key=lambda item: (
                -item.ranking_score,
                str(item.candidate.product.id),
            ),
        )

        return tuple(
            RankedCandidate(
                candidate=item.candidate,
                ranking_score=item.ranking_score,
                rank=position,
            )
            for position, item in enumerate(ranked, start=1)
        )

    @abstractmethod
    def get_ranking_signal(
        self,
        candidate: RecommendationCandidate,
    ) -> float:
        """Return the numeric signal used by this strategy's ranker."""

    @staticmethod
    def normalize_scores(scores: Sequence[float]) -> list[float]:
        """Min-max normalize scores while preserving their ordering."""
        if not scores:
            return []

        minimum = min(scores)
        maximum = max(scores)

        if maximum == minimum:
            return [1.0 for _ in scores]

        difference = maximum - minimum

        return [
            (score - minimum) / difference
            for score in scores
        ]
