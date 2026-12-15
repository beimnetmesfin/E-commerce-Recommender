
from collections.abc import Callable, Sequence
from uuid import UUID

from sqlalchemy.orm import Session

from bamo.database.models.product import Product
from bamo.recommendation.candidate_generation.candidate import (
    CandidateScoreType,
    CandidateStrategy,
    RecommendationCandidate,
)
from bamo.recommendation.candidate_generation.sources.semantic import (
    SemanticCandidateSource,
)
from bamo.recommendation.candidate_generation.sources.similar_products import (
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


class CandidateGenerationService:
    """
    Coordinate candidate generation from multiple retrieval sources.

    Existing methods preserve the legacy (Product, score) tuple contract.
    Metadata-aware methods wrap those results without changing retrieval.
    """

    def __init__(
        self,
        semantic_source: SemanticCandidateSource,
        similar_product_source: SimilarProductSource,
        trending_source: TrendingCandidateSource,
        personalized_source: PersonalizedCandidateSource | None = None,
        frequently_bought_together_source: (
            FrequentlyBoughtTogetherCandidateSource | None
        ) = None,
        cold_start_source: ColdStartCandidateSource | None = None,
    ):
        self.semantic_source = semantic_source
        self.similar_product_source = similar_product_source
        self.trending_source = trending_source
        self.personalized_source = personalized_source
        self.frequently_bought_together_source = (
            frequently_bought_together_source
        )
        self.cold_start_source = cold_start_source

    @staticmethod
    def _attach_metadata(
        results: Sequence[tuple[Product, int | float | None]],
        strategy: CandidateStrategy,
        score_type: CandidateScoreType,
        metadata_factory: (
            Callable[[Product, int | float | None], dict[str, object]]
            | None
        ) = None,
    ) -> list[RecommendationCandidate]:
        """Wrap legacy retrieval results with strategy metadata."""

        candidates = []

        for product, score in results:
            metadata = (
                metadata_factory(product, score)
                if metadata_factory is not None
                else {}
            )

            candidates.append(
                RecommendationCandidate(
                    product=product,
                    strategy=strategy,
                    raw_score=score,
                    score_type=score_type,
                    metadata=metadata,
                )
            )

        return candidates

    # ---------------------------------------------------------
    # Existing tuple-returning methods. Keep these compatible.
    # ---------------------------------------------------------

    def generate_candidates(
        self,
        db: Session,
        tenant_id: UUID,
        query: str,
        limit: int = 10,
    ):
        """Generate candidates using semantic text retrieval."""

        return self.semantic_source.retrieve_candidates(
            db=db,
            tenant_id=tenant_id,
            query=query,
            limit=limit,
        )

    def generate_similar_products(
        self,
        db: Session,
        tenant_id: UUID,
        product_id: UUID,
        limit: int = 10,
    ):
        """Generate candidates similar to a selected product."""

        return self.similar_product_source.retrieve_similar_products(
            db=db,
            tenant_id=tenant_id,
            product_id=product_id,
            limit=limit,
        )

    def generate_trending_products(
        self,
        db: Session,
        tenant_id: UUID,
        limit: int = 10,
    ):
        """Generate candidates using recent popularity."""

        return self.trending_source.retrieve_trending_products(
            db=db,
            tenant_id=tenant_id,
            limit=limit,
        )

    def generate_personalized_products(
        self,
        db: Session,
        tenant_id: UUID,
        customer_id: UUID,
        limit: int = 10,
    ):
        """Generate candidates based on a customer's interaction history."""

        if self.personalized_source is None:
            raise RuntimeError(
                "Personalized candidate source is not configured."
            )

        return self.personalized_source.retrieve_personalized_products(
            db=db,
            tenant_id=tenant_id,
            customer_id=customer_id,
            limit=limit,
        )

    def generate_frequently_bought_together(
        self,
        db: Session,
        tenant_id: UUID,
        product_id: UUID,
        limit: int = 10,
        min_support: int = 2,
    ):
        """Generate candidates purchased alongside a target product."""

        if self.frequently_bought_together_source is None:
            raise RuntimeError(
                "Frequently bought together candidate source "
                "is not configured."
            )

        return (
            self.frequently_bought_together_source
            .retrieve_frequently_bought_together(
                db=db,
                tenant_id=tenant_id,
                product_id=product_id,
                limit=limit,
                min_support=min_support,
            )
        )

    def generate_cold_start_products(
        self,
        db: Session,
        tenant_id: UUID,
        limit: int = 10,
    ):
        """Generate discovery candidates for cold-start situations."""

        if self.cold_start_source is None:
            raise RuntimeError(
                "Cold-start candidate source is not configured."
            )

        return self.cold_start_source.retrieve_cold_start_products(
            db=db,
            tenant_id=tenant_id,
            limit=limit,
        )

    # ---------------------------------------------------------
    # New metadata-aware methods.
    # ---------------------------------------------------------

    def generate_candidates_with_metadata(
        self,
        db: Session,
        tenant_id: UUID,
        query: str,
        limit: int = 10,
    ) -> list[RecommendationCandidate]:
        results = self.generate_candidates(
            db=db,
            tenant_id=tenant_id,
            query=query,
            limit=limit,
        )

        return self._attach_metadata(
            results,
            CandidateStrategy.SEMANTIC_SEARCH,
            CandidateScoreType.SIMILARITY,
        )

    def generate_similar_products_with_metadata(
        self,
        db: Session,
        tenant_id: UUID,
        product_id: UUID,
        limit: int = 10,
    ) -> list[RecommendationCandidate]:
        results = self.generate_similar_products(
            db=db,
            tenant_id=tenant_id,
            product_id=product_id,
            limit=limit,
        )

        return self._attach_metadata(
            results,
            CandidateStrategy.SIMILAR_PRODUCTS,
            CandidateScoreType.SIMILARITY,
        )

    def generate_trending_products_with_metadata(
        self,
        db: Session,
        tenant_id: UUID,
        limit: int = 10,
    ) -> list[RecommendationCandidate]:
        results = self.generate_trending_products(
            db=db,
            tenant_id=tenant_id,
            limit=limit,
        )

        return self._attach_metadata(
            results,
            CandidateStrategy.TRENDING,
            CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE,
        )

    def generate_personalized_products_with_metadata(
        self,
        db: Session,
        tenant_id: UUID,
        customer_id: UUID,
        limit: int = 10,
    ) -> list[RecommendationCandidate]:
        results = self.generate_personalized_products(
            db=db,
            tenant_id=tenant_id,
            customer_id=customer_id,
            limit=limit,
        )

        return self._attach_metadata(
            results,
            CandidateStrategy.PERSONALIZED,
            CandidateScoreType.SIMILARITY,
        )

    def generate_frequently_bought_together_with_metadata(
        self,
        db: Session,
        tenant_id: UUID,
        product_id: UUID,
        limit: int = 10,
        min_support: int = 2,
    ) -> list[RecommendationCandidate]:
        results = self.generate_frequently_bought_together(
            db=db,
            tenant_id=tenant_id,
            product_id=product_id,
            limit=limit,
            min_support=min_support,
        )

        return self._attach_metadata(
            results,
            CandidateStrategy.FREQUENTLY_BOUGHT_TOGETHER,
            CandidateScoreType.DISTINCT_ELIGIBLE_ORDER_SUPPORT,
        )

    def generate_cold_start_products_with_metadata(
        self,
        db: Session,
        tenant_id: UUID,
        limit: int = 10,
    ) -> list[RecommendationCandidate]:
        results = self.generate_cold_start_products(
            db=db,
            tenant_id=tenant_id,
            limit=limit,
        )

        def cold_start_metadata(
            product: Product,
            score: int | float | None,
        ) -> dict[str, object]:
            return {
                "origin": (
                    "trending"
                    if score is not None
                    else "catalog_fallback"
                )
            }

        candidates = []

        for product, score in results:
            origin = (
                "trending"
                if score is not None
                else "catalog_fallback"
            )

            candidates.append(
                RecommendationCandidate(
                    product=product,
                    strategy=CandidateStrategy.COLD_START,
                    raw_score=score,
                    score_type=(
                        CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE
                        if score is not None
                        else CandidateScoreType.UNSCORED
                    ),
                    metadata=cold_start_metadata(product, score),
                )
            )

        return candidates
