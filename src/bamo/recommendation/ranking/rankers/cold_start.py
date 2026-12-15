
from datetime import datetime, timezone
from math import log1p

from bamo.recommendation.candidate_generation.candidate import (
    CandidateScoreType,
    CandidateStrategy,
    RecommendationCandidate,
)
from bamo.recommendation.ranking.base import BaseStrategyRanker


class ColdStartRanker(BaseStrategyRanker):
    strategy = CandidateStrategy.COLD_START
    score_type = CandidateScoreType.UNSCORED

    def rank(self, candidates):
        if not candidates:
            return ()

        for candidate in candidates:
            origin = candidate.metadata.get("origin")

            if origin == "trending":
                if (
                    candidate.score_type
                    != CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE
                ):
                    raise ValueError(
                        "Trending cold-start candidates require "
                        "weighted interaction scores."
                    )

            elif origin == "catalog_fallback":
                if candidate.score_type != CandidateScoreType.UNSCORED:
                    raise ValueError(
                        "Catalog fallback candidates must be unscored."
                    )

            else:
                raise ValueError(
                    "Cold-start candidate must have a valid origin."
                )

        return self._rank_cold_start(candidates)

    def _rank_cold_start(self, candidates):
        signals = [
            self.get_ranking_signal(candidate)
            for candidate in candidates
        ]

        normalized = self.normalize_scores(signals)

        ranked = [
            (candidate, normalized[index])
            for index, candidate in enumerate(candidates)
        ]

        ranked.sort(
            key=lambda item: (
                -item[1],
                str(item[0].product.id),
            )
        )

        from bamo.recommendation.ranking.schemas import RankedCandidate

        return tuple(
            RankedCandidate(
                candidate=candidate,
                ranking_score=score,
                rank=position,
            )
            for position, (candidate, score) in enumerate(
                ranked,
                start=1,
            )
        )

    def get_ranking_signal(
        self,
        candidate: RecommendationCandidate,
    ) -> float:
        origin = candidate.metadata.get("origin")

        if origin == "trending":
            score = candidate.raw_score

            if score is None or score < 0:
                raise ValueError(
                    "Trending cold-start candidates require "
                    "a non-negative interaction score."
                )

            return log1p(float(score))

        if origin == "catalog_fallback":
            created_at = candidate.product.created_at

            if created_at is None:
                raise ValueError(
                    "Catalog fallback products require created_at."
                )

            if created_at.tzinfo is None:
                created_at = created_at.replace(tzinfo=timezone.utc)

            age_days = max(
                0.0,
                (
                    datetime.now(timezone.utc) - created_at
                ).total_seconds() / 86400,
            )

            return 0.5 ** (age_days / 180.0)

        raise ValueError("Invalid cold-start candidate origin.")
