
from math import log1p

from bamo.recommendation.candidate_generation.candidate import (
    CandidateScoreType,
    CandidateStrategy,
    RecommendationCandidate,
)
from bamo.recommendation.ranking.base import BaseStrategyRanker


class FrequentlyBoughtTogetherRanker(BaseStrategyRanker):
    strategy = CandidateStrategy.FREQUENTLY_BOUGHT_TOGETHER
    score_type = CandidateScoreType.DISTINCT_ELIGIBLE_ORDER_SUPPORT

    def get_ranking_signal(
        self,
        candidate: RecommendationCandidate,
    ) -> float:
        score = candidate.raw_score

        if score is None or score < 1:
            raise ValueError(
                "Frequently bought together candidates require "
                "order support of at least one."
            )

        return log1p(float(score))
