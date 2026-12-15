
from collections.abc import Sequence
from uuid import UUID

from sqlalchemy.orm import Session

from bamo.ml.user_profiles.builder import UserProfileBuilder
from bamo.ml.workers.runtime import get_tenant_index_builder

from bamo.recommendation.business_rules.context import (
    RecommendationContext,
)
from bamo.recommendation.business_rules.policies import (
    RecommendationPolicy,
)
from bamo.recommendation.candidate_generation.candidate import (
    RecommendationCandidate,
)
from bamo.recommendation.candidate_generation.service import (
    CandidateGenerationService,
)
from bamo.recommendation.candidate_generation.sources.semantic import (
    RecommendationIndexNotReadyError,
    SemanticCandidateSource,
)
from bamo.recommendation.candidate_generation.sources.similar_products import (
    RecommendationProductNotFoundError,
    SimilarProductSource,
)
from bamo.recommendation.candidate_generation.sources.trending import (
    TrendingCandidateSource,
)
from bamo.recommendation.candidate_generation.sources.personalized import (
    PersonalizedCandidateSource,
)
from bamo.recommendation.candidate_generation.sources.frequently_bought_together import (
    FrequentlyBoughtTogetherCandidateSource,
)
from bamo.recommendation.candidate_generation.sources.cold_start import (
    ColdStartCandidateSource,
)
from bamo.recommendation.orchestration import (
    RecommendationOrchestrator,
)
from bamo.recommendation.orchestration.schemas import (
    RecommendationOrchestrationResult,
)


class RecommendationService:
    """
    Public recommendation service.

    Coordinates candidate generation and recommendation orchestration.

    Existing tuple-based retrieval methods remain compatible.
    Metadata-aware retrieval methods preserve candidate provenance.
    Orchestration applies shared business rules, strategy-specific
    ranking, fusion, deduplication, and category diversity.
    """

    def __init__(
        self,
        embedding_service,
        index_manager,
        session_factory=None,
        trending_repository=None,
        trending_clock=None,
        profile_builder=None,
        fbbt_repository=None,
        cold_start_catalog_repository=None,
        orchestrator=None,
    ):
        semantic_source = SemanticCandidateSource(
            embedding_service=embedding_service,
            index_manager=index_manager,
            session_factory=session_factory,
        )

        similar_product_source = SimilarProductSource(
            semantic_source=semantic_source,
        )

        trending_source = TrendingCandidateSource(
            repository=trending_repository,
            clock=trending_clock,
        )

        if profile_builder is None:
            profile_builder = UserProfileBuilder(
                embedding_service=embedding_service,
            )

        personalized_source = PersonalizedCandidateSource(
            profile_builder=profile_builder,
            semantic_source=semantic_source,
        )

        frequently_bought_together_source = (
            FrequentlyBoughtTogetherCandidateSource(
                repository=fbbt_repository,
            )
        )

        cold_start_source = ColdStartCandidateSource(
            trending_source=trending_source,
            catalog_repository=cold_start_catalog_repository,
        )

        self.candidate_generation_service = CandidateGenerationService(
            semantic_source=semantic_source,
            similar_product_source=similar_product_source,
            trending_source=trending_source,
            personalized_source=personalized_source,
            frequently_bought_together_source=(
                frequently_bought_together_source
            ),
            cold_start_source=cold_start_source,
        )

        # Keep orchestration injectable for isolated tests and configuration.
        self.orchestrator = (
            orchestrator
            if orchestrator is not None
            else RecommendationOrchestrator()
        )

    # ---------------------------------------------------------
    # Existing tuple-returning public methods. Keep compatible.
    # ---------------------------------------------------------

    def retrieve_candidates(
        self,
        db: Session,
        tenant_id: UUID,
        query: str,
        limit: int = 10,
    ):
        return self.candidate_generation_service.generate_candidates(
            db=db,
            tenant_id=tenant_id,
            query=query,
            limit=limit,
        )

    def retrieve_similar_products(
        self,
        db: Session,
        tenant_id: UUID,
        product_id: UUID,
        limit: int = 10,
    ):
        return self.candidate_generation_service.generate_similar_products(
            db=db,
            tenant_id=tenant_id,
            product_id=product_id,
            limit=limit,
        )

    def retrieve_trending_products(
        self,
        db: Session,
        tenant_id: UUID,
        limit: int = 10,
    ):
        return self.candidate_generation_service.generate_trending_products(
            db=db,
            tenant_id=tenant_id,
            limit=limit,
        )

    def retrieve_personalized_products(
        self,
        db: Session,
        tenant_id: UUID,
        customer_id: UUID,
        limit: int = 10,
    ):
        return (
            self.candidate_generation_service
            .generate_personalized_products(
                db=db,
                tenant_id=tenant_id,
                customer_id=customer_id,
                limit=limit,
            )
        )

    def retrieve_frequently_bought_together(
        self,
        db: Session,
        tenant_id: UUID,
        product_id: UUID,
        limit: int = 10,
        min_support: int = 2,
    ):
        return (
            self.candidate_generation_service
            .generate_frequently_bought_together(
                db=db,
                tenant_id=tenant_id,
                product_id=product_id,
                limit=limit,
                min_support=min_support,
            )
        )

    def retrieve_cold_start_products(
        self,
        db: Session,
        tenant_id: UUID,
        limit: int = 10,
    ):
        return (
            self.candidate_generation_service
            .generate_cold_start_products(
                db=db,
                tenant_id=tenant_id,
                limit=limit,
            )
        )

    # ---------------------------------------------------------
    # Metadata-aware candidate retrieval methods.
    # ---------------------------------------------------------

    def retrieve_candidates_with_metadata(
        self,
        db: Session,
        tenant_id: UUID,
        query: str,
        limit: int = 10,
    ) -> list[RecommendationCandidate]:
        return (
            self.candidate_generation_service
            .generate_candidates_with_metadata(
                db=db,
                tenant_id=tenant_id,
                query=query,
                limit=limit,
            )
        )

    def retrieve_similar_products_with_metadata(
        self,
        db: Session,
        tenant_id: UUID,
        product_id: UUID,
        limit: int = 10,
    ) -> list[RecommendationCandidate]:
        return (
            self.candidate_generation_service
            .generate_similar_products_with_metadata(
                db=db,
                tenant_id=tenant_id,
                product_id=product_id,
                limit=limit,
            )
        )

    def retrieve_trending_products_with_metadata(
        self,
        db: Session,
        tenant_id: UUID,
        limit: int = 10,
    ) -> list[RecommendationCandidate]:
        return (
            self.candidate_generation_service
            .generate_trending_products_with_metadata(
                db=db,
                tenant_id=tenant_id,
                limit=limit,
            )
        )

    def retrieve_personalized_products_with_metadata(
        self,
        db: Session,
        tenant_id: UUID,
        customer_id: UUID,
        limit: int = 10,
    ) -> list[RecommendationCandidate]:
        return (
            self.candidate_generation_service
            .generate_personalized_products_with_metadata(
                db=db,
                tenant_id=tenant_id,
                customer_id=customer_id,
                limit=limit,
            )
        )

    def retrieve_frequently_bought_together_with_metadata(
        self,
        db: Session,
        tenant_id: UUID,
        product_id: UUID,
        limit: int = 10,
        min_support: int = 2,
    ) -> list[RecommendationCandidate]:
        return (
            self.candidate_generation_service
            .generate_frequently_bought_together_with_metadata(
                db=db,
                tenant_id=tenant_id,
                product_id=product_id,
                limit=limit,
                min_support=min_support,
            )
        )

    def retrieve_cold_start_products_with_metadata(
        self,
        db: Session,
        tenant_id: UUID,
        limit: int = 10,
    ) -> list[RecommendationCandidate]:
        return (
            self.candidate_generation_service
            .generate_cold_start_products_with_metadata(
                db=db,
                tenant_id=tenant_id,
                limit=limit,
            )
        )

    # ---------------------------------------------------------
    # Recommendation orchestration.
    # ---------------------------------------------------------

    def orchestrate_candidates(
        self,
        candidates: Sequence[RecommendationCandidate],
        context: RecommendationContext,
        policy: RecommendationPolicy | None = None,
    ) -> RecommendationOrchestrationResult:
        """
        Apply the complete recommendation pipeline to generated candidates.

        The caller chooses which strategies to run and supplies their
        metadata-aware candidates. This method does not silently invoke
        unrelated strategies or generate synthetic fallback candidates.
        """

        return self.orchestrator.orchestrate(
            candidates=candidates,
            context=context,
            policy=policy,
        )


def get_recommendation_service() -> RecommendationService:
    """Create the recommendation service using the shared index builder."""

    builder = get_tenant_index_builder()

    return RecommendationService(
        embedding_service=builder.embedding_service,
        index_manager=builder.index_manager,
    )
