
from bamo.recommendation.candidate_generation.candidate import (
    CandidateScoreType,
    CandidateStrategy,
    RecommendationCandidate,
)
from bamo.recommendation.ranking.base import BaseStrategyRanker


class PersonalizedRanker(BaseStrategyRanker):
    strategy = CandidateStrategy.PERSONALIZED
    score_type = CandidateScoreType.SIMILARITY

    def get_ranking_signal(
        self,
        candidate: RecommendationCandidate,
    ) -> float:
        return float(candidate.raw_score)
