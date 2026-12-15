
from bamo.recommendation.candidate_generation.candidate import (
    CandidateScoreType,
    CandidateStrategy,
    RecommendationCandidate,
)
from bamo.recommendation.ranking.base import BaseStrategyRanker


class SimilarProductsRanker(BaseStrategyRanker):
    strategy = CandidateStrategy.SIMILAR_PRODUCTS
    score_type = CandidateScoreType.SIMILARITY

    def get_ranking_signal(
        self,
        candidate: RecommendationCandidate,
    ) -> float:
        return float(candidate.raw_score)
