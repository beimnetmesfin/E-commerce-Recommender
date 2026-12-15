
from math import log1p

from bamo.recommendation.candidate_generation.candidate import (
    CandidateScoreType,
    CandidateStrategy,
    RecommendationCandidate,
)
from bamo.recommendation.ranking.base import BaseStrategyRanker


class TrendingRanker(BaseStrategyRanker):
    strategy = CandidateStrategy.TRENDING
    score_type = CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE

    def get_ranking_signal(
        self,
        candidate: RecommendationCandidate,
    ) -> float:
        score = candidate.raw_score

        if score is None or score < 0:
            raise ValueError(
                "Trending candidates require a non-negative score."
            )

        return log1p(float(score))
