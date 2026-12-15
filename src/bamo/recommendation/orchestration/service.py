from typing import Sequence

from bamo.recommendation.business_rules.context import RecommendationContext
from bamo.recommendation.business_rules.defaults import (
    get_default_recommendation_policy,
)
from bamo.recommendation.business_rules.engine import (
    BusinessRulesEngine,
)
from bamo.recommendation.business_rules.policies import RecommendationPolicy
from bamo.recommendation.candidate_generation.candidate import (
    RecommendationCandidate,
)
from bamo.recommendation.orchestration.diversity import (
    apply_category_diversity,
)
from bamo.recommendation.orchestration.fusion import (
    fuse_ranked_candidates,
)
from bamo.recommendation.orchestration.schemas import (
    FinalRecommendation,
    OrchestrationConfig,
    RecommendationOrchestrationResult,
)
from bamo.recommendation.ranking import RankingService


class RecommendationOrchestrator:
    """Coordinates filtering, strategy ranking, fusion, and diversity."""

    def __init__(
        self,
        business_rules_engine: BusinessRulesEngine | None = None,
        ranking_service: RankingService | None = None,
        config: OrchestrationConfig | None = None,
    ) -> None:
        self.business_rules_engine = (
            business_rules_engine or BusinessRulesEngine()
        )
        self.ranking_service = ranking_service or RankingService()
        self.config = config or OrchestrationConfig()

    def orchestrate(
        self,
        candidates: Sequence[RecommendationCandidate],
        context: RecommendationContext,
        policy: RecommendationPolicy | None = None,
    ) -> RecommendationOrchestrationResult:
        """
        Produce final recommendations from metadata-aware candidates.

        The existing business rules and strategy-specific rankers remain
        responsible for their own behavior. This service coordinates them.
        """

        if not isinstance(context, RecommendationContext):
            raise ValueError(
                "context must be a RecommendationContext instance."
            )

        if any(
            not isinstance(candidate, RecommendationCandidate)
            for candidate in candidates
        ):
            raise ValueError(
                "Orchestration accepts RecommendationCandidate objects only."
            )

        active_policy = (
            policy
            if policy is not None
            else get_default_recommendation_policy()
        )

        business_rules_result = self.business_rules_engine.apply(
            candidates=candidates,
            context=context,
            policy=active_policy,
        )

        eligible_candidates = business_rules_result.eligible_candidates

        # Business Rules also supports legacy tuples, but orchestration
        # deliberately accepts metadata-aware candidates only.
        if any(
            not isinstance(candidate, RecommendationCandidate)
            for candidate in eligible_candidates
        ):
            raise ValueError(
                "Orchestration requires metadata-aware eligible candidates."
            )

        ranked_by_strategy = self.ranking_service.rank_by_strategy(
            eligible_candidates
        )

        fused_candidates = fuse_ranked_candidates(
            ranked_by_strategy=ranked_by_strategy,
            strategy_weights=self.config.strategy_weights or {},
            rrf_k=self.config.rrf_k,
        )

        diversified_candidates = apply_category_diversity(
            candidates=fused_candidates,
            top_k=self.config.top_k,
            max_per_category=self.config.max_per_category,
        )

        recommendations = tuple(
            FinalRecommendation(
                candidate=item.candidate,
                score=item.fusion_score,
                rank=position,
                contributions=item.contributions,
            )
            for position, item in enumerate(
                diversified_candidates,
                start=1,
            )
        )

        return RecommendationOrchestrationResult(
            recommendations=recommendations,
            business_rules_result=business_rules_result,
            ranked_by_strategy=ranked_by_strategy,
        )