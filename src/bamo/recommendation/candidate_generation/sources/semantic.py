
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from bamo.database.models.product import Product
from bamo.database.session import get_session_factory
from bamo.ml.workers.tenant_lock import acquire_tenant_lock


class RecommendationIndexNotReadyError(Exception):
    """Raised when a tenant has no published product index."""


class SemanticCandidateSource:
    """
    Retrieve product candidates from a tenant-specific FAISS index.

    Supports both text-based semantic retrieval and retrieval
    using an embedding generated from a product.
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

        # Keep the default provider lazy. An injected sessionmaker
        # is used directly; the default provider must first return it.
        self.session_factory = session_factory or get_session_factory

    @staticmethod
    def _normalize_tenant_id(tenant_id: UUID) -> UUID:
        if isinstance(tenant_id, UUID):
            return tenant_id

        try:
            return UUID(str(tenant_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid tenant ID.") from exc

    @staticmethod
    def _validate_limit(limit: int) -> None:
        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or not 1 <= limit <= 100
        ):
            raise ValueError("Limit must be between 1 and 100.")

    @staticmethod
    def _normalize_excluded_ids(
        exclude_product_ids,
    ) -> set[UUID]:
        if not exclude_product_ids:
            return set()

        try:
            return {
                product_id
                if isinstance(product_id, UUID)
                else UUID(str(product_id))
                for product_id in exclude_product_ids
            }
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid excluded product ID.") from exc

    def _refresh_tenant_index(self, tenant_id: UUID) -> None:
        """Refresh the tenant index while holding its database lock."""

        try:
            factory = self.session_factory

            # get_session_factory is a provider function. Calling it
            # returns the actual SQLAlchemy sessionmaker.
            if factory is get_session_factory:
                factory = factory()

            # A sessionmaker creates a Session; the Session is the
            # context manager, not the sessionmaker itself.
            with factory() as refresh_db:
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
        exclude_product_ids: set[UUID] | None = None,
    ) -> list[tuple[Product, float]]:
        """Verify candidates against active tenant products."""

        if not ranked_candidates:
            return []

        excluded_ids = exclude_product_ids or set()

        candidate_ids = [
            product_id
            for product_id, _ in ranked_candidates
            if product_id not in excluded_ids
        ]

        if not candidate_ids:
            return []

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

        # Restore the original FAISS ranking.
        verified_results = []

        for product_id, score in ranked_candidates:
            if product_id in excluded_ids:
                continue

            product = products_by_id.get(product_id)

            if product is not None:
                verified_results.append((product, score))

        return verified_results

    def retrieve_by_embedding(
        self,
        db: Session,
        tenant_id: UUID,
        query_embedding,
        limit: int = 10,
        exclude_product_ids=None,
    ) -> list[tuple[Product, float]]:
        """
        Retrieve active tenant products using an existing embedding.

        Shared by semantic search and similar-product retrieval.
        """

        tenant_id = self._normalize_tenant_id(tenant_id)
        self._validate_limit(limit)

        excluded_ids = self._normalize_excluded_ids(
            exclude_product_ids
        )

        self._refresh_tenant_index(tenant_id)

        indexed_count = self.index_manager.get_product_count(
            tenant_id
        )

        if indexed_count == 0:
            return []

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
                exclude_product_ids=excluded_ids,
            )

            if len(verified_results) >= limit:
                return verified_results[:limit]

            if len(ranked_candidates) < search_limit:
                return verified_results

            if search_limit >= indexed_count:
                return verified_results

            # Expand when excluded, inactive, or deleted products
            # reduce the number of usable candidates.
            search_limit = min(
                search_limit * 2,
                indexed_count,
            )

    def retrieve_candidates(
        self,
        db: Session,
        tenant_id: UUID,
        query: str,
        limit: int = 10,
    ) -> list[tuple[Product, float]]:
        """Retrieve ranked semantic candidates for one tenant."""

        tenant_id = self._normalize_tenant_id(tenant_id)
        self._validate_limit(limit)

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must not be empty.")

        query_embedding = self.embedding_service.encode(
            [query.strip()],
            batch_size=1,
        )

        return self.retrieve_by_embedding(
            db=db,
            tenant_id=tenant_id,
            query_embedding=query_embedding,
            limit=limit,
        )
