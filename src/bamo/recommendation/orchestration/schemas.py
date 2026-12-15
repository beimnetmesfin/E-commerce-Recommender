from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType

from bamo.recommendation.business_rules.engine import BusinessRulesResult
from bamo.recommendation.candidate_generation.candidate import (
    CandidateStrategy,
    RecommendationCandidate,
)
from bamo.recommendation.ranking.schemas import RankedCandidate


@dataclass(frozen=True, slots=True)
class StrategyContribution:
    """One strategy's contribution to a fused product recommendation."""

    candidate: RecommendationCandidate
    strategy: CandidateStrategy
    strategy_rank: int
    ranking_score: float
    fusion_score: float


@dataclass(frozen=True, slots=True)
class FusedCandidate:
    """A product combined across one or more strategy rankings."""

    candidate: RecommendationCandidate
    fusion_score: float
    contributions: tuple[StrategyContribution, ...]
    best_rank: int


@dataclass(frozen=True, slots=True)
class FinalRecommendation:
    """A final recommendation with preserved strategy provenance."""

    candidate: RecommendationCandidate
    score: float
    rank: int
    contributions: tuple[StrategyContribution, ...]


@dataclass(frozen=True, slots=True)
class OrchestrationConfig:
    """Configurable cross-strategy fusion and diversity settings."""

    top_k: int = 10
    max_per_category: int | None = 3
    rrf_k: int = 60
    strategy_weights: Mapping[CandidateStrategy, float] | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.top_k, bool)
            or not isinstance(self.top_k, int)
            or self.top_k < 1
        ):
            raise ValueError("top_k must be a positive integer.")

        if (
            self.max_per_category is not None
            and (
                isinstance(self.max_per_category, bool)
                or not isinstance(self.max_per_category, int)
                or self.max_per_category < 1
            )
        ):
            raise ValueError(
                "max_per_category must be a positive integer or None."
            )

        if (
            isinstance(self.rrf_k, bool)
            or not isinstance(self.rrf_k, int)
            or self.rrf_k < 1
        ):
            raise ValueError("rrf_k must be a positive integer.")

        weights = self.strategy_weights

        if weights is None:
            weights = {
                strategy: 1.0
                for strategy in CandidateStrategy
            }

        if not isinstance(weights, Mapping):
            raise ValueError("strategy_weights must be a mapping.")

        validated_weights = {}

        for strategy, weight in weights.items():
            if not isinstance(strategy, CandidateStrategy):
                raise ValueError("Invalid strategy weight key.")

            if (
                isinstance(weight, bool)
                or not isinstance(weight, (int, float))
                or not isfinite(weight)
                or weight < 0
            ):
                raise ValueError(
                    "Strategy weights must be finite, non-negative numbers."
                )

            validated_weights[strategy] = float(weight)

        if not any(weight > 0 for weight in validated_weights.values()):
            raise ValueError("At least one strategy weight must be positive.")

        object.__setattr__(
            self,
            "strategy_weights",
            MappingProxyType(validated_weights),
        )


@dataclass(frozen=True, slots=True)
class RecommendationOrchestrationResult:
    """Complete result of the recommendation orchestration pipeline."""

    recommendations: tuple[FinalRecommendation, ...]
    business_rules_result: BusinessRulesResult
    ranked_by_strategy: Mapping[
        CandidateStrategy,
        tuple[RankedCandidate, ...],
    ]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "ranked_by_strategy",
            MappingProxyType(dict(self.ranked_by_strategy)),
        )

    @property
    def total_recommended(self) -> int:
        return len(self.recommendations)

    @property
    def total_excluded(self) -> int:
        return self.business_rules_result.total_excluded