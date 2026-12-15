
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from bamo.database.models.product import Product
from bamo.ml.feature_engineering.product_text import build_product_text
from bamo.recommendation.candidate_generation.sources.semantic import (
    SemanticCandidateSource,
)


class RecommendationProductNotFoundError(LookupError):
    """Raised when the requested product is not active in the tenant catalog."""


class SimilarProductSource:
    """
    Retrieve products similar to a selected product.

    The selected product is converted into text using the same
    feature-engineering function used when building the product index.
    Its embedding is searched against the tenant's FAISS index.
    """

    def __init__(
        self,
        semantic_source: SemanticCandidateSource,
    ):
        self.semantic_source = semantic_source

    def retrieve_similar_products(
        self,
        db: Session,
        tenant_id: UUID,
        product_id: UUID,
        limit: int = 10,
    ) -> list[tuple[Product, float]]:
        """Return similar active products, excluding the source product."""

        try:
            tenant_id = (
                tenant_id
                if isinstance(tenant_id, UUID)
                else UUID(str(tenant_id))
            )
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid tenant ID.") from exc

        try:
            product_id = (
                product_id
                if isinstance(product_id, UUID)
                else UUID(str(product_id))
            )
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid product ID.") from exc

        self.semantic_source._validate_limit(limit)

        statement = select(Product).where(
            Product.id == product_id,
            Product.tenant_id == tenant_id,
            Product.is_active.is_(True),
        )

        product = db.scalar(statement)

        if product is None:
            raise RecommendationProductNotFoundError(
                "The requested product was not found."
            )

        product_text = build_product_text(product)

        product_embedding = self.semantic_source.embedding_service.encode(
            [product_text],
            batch_size=1,
        )

        return self.semantic_source.retrieve_by_embedding(
            db=db,
            tenant_id=tenant_id,
            query_embedding=product_embedding,
            limit=limit,
            exclude_product_ids={product.id},
        )
