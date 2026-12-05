
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from bamo.database.models.product import Product
from bamo.database.session import get_session_factory
from bamo.ml.workers.runtime import get_tenant_index_builder
from bamo.ml.workers.tenant_lock import acquire_tenant_lock


class RecommendationIndexNotReadyError(Exception):
    """Raised when a tenant has no published product index."""


class RecommendationService:
    """
    Retrieve semantically relevant product candidates for one tenant.

    Candidate retrieval uses the tenant's FAISS index, then verifies
    every candidate against the tenant-scoped product database.

    Search expands adaptively when inactive or deleted products leave
    fewer valid candidates than the requested limit.
    """

    def __init__(
        self,
        embedding_service,
        index_manager,
        session_factory=None,
    ):
        if embedding_service.dimension != index_manager.dimension:
            raise ValueError(
                "Embedding service dimension does not match "
                "the index manager dimension."
            )

        self.embedding_service = embedding_service
        self.index_manager = index_manager
        self.session_factory = (
            session_factory or get_session_factory
        )

    def _refresh_tenant_index(self, tenant_id: UUID) -> None:
        """
        Refresh the in-memory index under the tenant advisory lock.

        A separate short-lived database session ensures that the API
        request's database transaction does not retain this lock.
        """

        try:
            with self.session_factory() as refresh_db:
                acquire_tenant_lock(refresh_db, tenant_id)

                self.index_manager.refresh_tenant(tenant_id)

                refresh_db.commit()

        except FileNotFoundError as exc:
            raise RecommendationIndexNotReadyError(
                "The tenant does not have a published product index."
            ) from exc

    def _get_active_candidates(
        self,
        db: Session,
        tenant_id: UUID,
        ranked_candidates: list[tuple[UUID, float]],
    ) -> list[tuple[Product, float]]:
        """Verify candidate IDs against active products for one tenant."""

        if not ranked_candidates:
            return []

        candidate_ids = [
            product_id
            for product_id, _ in ranked_candidates
        ]

        statement = select(Product).where(
            Product.tenant_id == tenant_id,
            Product.id.in_(candidate_ids),
            Product.is_active.is_(True),
        )

        products = db.scalars(statement).all()

        products_by_id = {
            product.id: product
            for product in products
        }

        # SQL IN queries do not guarantee ordering.
        # Reconstruct the original FAISS ranking explicitly.
        verified_results = []

        for product_id, score in ranked_candidates:
            product = products_by_id.get(product_id)

            if product is not None:
                verified_results.append((product, score))

        return verified_results

    def retrieve_candidates(
        self,
        db: Session,
        tenant_id: UUID,
        query: str,
        limit: int = 10,
    ) -> list[tuple[Product, float]]:
        """
        Retrieve ranked, active product candidates for a tenant.

        Expands FAISS retrieval when database filtering leaves too few
        valid candidates.

        Returns:
            Ordered (Product, similarity_score) pairs.
        """

        if not isinstance(tenant_id, UUID):
            try:
                tenant_id = UUID(str(tenant_id))
            except (ValueError, TypeError, AttributeError) as exc:
                raise ValueError("Invalid tenant ID.") from exc

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must not be empty.")

        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or not 1 <= limit <= 100
        ):
            raise ValueError("Limit must be between 1 and 100.")

        query_embedding = self.embedding_service.encode(
            [query.strip()],
            batch_size=1,
        )

        self._refresh_tenant_index(tenant_id)

        indexed_count = self.index_manager.get_product_count(
            tenant_id
        )

        if indexed_count == 0:
            return []

        # Never request more candidates than the tenant has indexed.
        search_limit = min(limit, indexed_count)

        while True:
            search_results = self.index_manager.search(
                tenant_id=tenant_id,
                query_embeddings=query_embedding,
                k=search_limit,
            )

            if not search_results or not search_results[0]:
                return []

            ranked_candidates = search_results[0]

            verified_results = self._get_active_candidates(
                db=db,
                tenant_id=tenant_id,
                ranked_candidates=ranked_candidates,
            )

            if len(verified_results) >= limit:
                return verified_results[:limit]

            # FAISS returned fewer results than requested. There are
            # no additional candidates available from this search.
            if len(ranked_candidates) < search_limit:
                return verified_results

            # The complete index has already been searched.
            if search_limit >= indexed_count:
                return verified_results

            # Expand the candidate pool, without exceeding index size.
            search_limit = min(
                search_limit * 2,
                indexed_count,
            )


def get_recommendation_service() -> RecommendationService:
    """
    Return a service using the shared API-process ML dependencies.
    """

    builder = get_tenant_index_builder()

    return RecommendationService(
        embedding_service=builder.embedding_service,
        index_manager=builder.index_manager,
    )
