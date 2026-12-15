
from types import MappingProxyType
from typing import Mapping, Sequence

from bamo.recommendation.candidate_generation.candidate import (
    CandidateStrategy,
    RecommendationCandidate,
)
from bamo.recommendation.ranking.rankers import (
    ColdStartRanker,
    FrequentlyBoughtTogetherRanker,
    PersonalizedRanker,
    SemanticSearchRanker,
    SimilarProductsRanker,
    TrendingRanker,
)
from bamo.recommendation.ranking.schemas import RankedCandidate


class RankingService:
    """Dispatch candidates to their strategy-specific rankers."""

    def __init__(self) -> None:
        self._rankers = {
            CandidateStrategy.SEMANTIC_SEARCH: SemanticSearchRanker(),
            CandidateStrategy.SIMILAR_PRODUCTS: SimilarProductsRanker(),
            CandidateStrategy.PERSONALIZED: PersonalizedRanker(),
            CandidateStrategy.TRENDING: TrendingRanker(),
            CandidateStrategy.FREQUENTLY_BOUGHT_TOGETHER:
                FrequentlyBoughtTogetherRanker(),
            CandidateStrategy.COLD_START: ColdStartRanker(),
        }

    def rank_by_strategy(
        self,
        candidates: Sequence[RecommendationCandidate],
    ) -> Mapping[CandidateStrategy, tuple[RankedCandidate, ...]]:
        """Return ranked candidate lists without cross-strategy merging."""
        grouped: dict[CandidateStrategy, list[RecommendationCandidate]] = {
            strategy: []
            for strategy in self._rankers
        }

        for candidate in candidates:
            if not isinstance(candidate, RecommendationCandidate):
                raise ValueError(
                    "RankingService accepts RecommendationCandidate objects only."
                )

            if candidate.strategy not in self._rankers:
                raise ValueError(
                    f"Unsupported candidate strategy: {candidate.strategy}"
                )

            grouped[candidate.strategy].append(candidate)

        ranked_results = {
            strategy: self._rankers[strategy].rank(strategy_candidates)
            for strategy, strategy_candidates in grouped.items()
        }

        return MappingProxyType(ranked_results)
