
from dataclasses import dataclass
from typing import Callable
from uuid import UUID

from sqlalchemy.orm import Session

from bamo.ml.embeddings.service import EmbeddingService
from bamo.ml.feature_engineering.product_text import build_products_text
from bamo.ml.vector_store.index_manager import IndexManager
from bamo.recommendation.repository import (
    DEFAULT_INDEX_BATCH_SIZE,
    list_indexable_products,
)


@dataclass(frozen=True)
class IndexBuildResult:
    """Summary and isolated index produced by an offline build."""

    tenant_id: UUID
    product_count: int
    batches_processed: int
    index_manager: IndexManager


def build_tenant_product_index(
    db: Session,
    tenant_id: UUID,
    embedding_service: EmbeddingService,
    batch_size: int = DEFAULT_INDEX_BATCH_SIZE,
    index_manager_factory: Callable[..., IndexManager] = IndexManager,
) -> IndexBuildResult:
    """
    Build an isolated in-memory FAISS index for one tenant.

    Products are loaded in database batches using keyset pagination.
    Each batch is converted into semantic text and encoded into vectors.

    A fresh IndexManager is created for this build. Existing index
    managers and their tenant indexes are never modified.

    This function does not persist or publish the resulting index.
    Persistence and safe publication belong to a separate lifecycle step.
    """

    if not isinstance(tenant_id, UUID):
        raise ValueError("tenant_id must be a UUID.")

    if (
        not isinstance(batch_size, int)
        or isinstance(batch_size, bool)
        or batch_size < 1
    ):
        raise ValueError("batch_size must be a positive integer.")

    dimension = embedding_service.dimension

    if (
        not isinstance(dimension, int)
        or isinstance(dimension, bool)
        or dimension <= 0
    ):
        raise ValueError("Embedding dimension must be a positive integer.")

    # Build into a new, isolated manager.
    # Do not modify an existing tenant index.
    staging_manager = index_manager_factory(
        dimension=dimension,
    )

    after_id = None
    product_count = 0
    batches_processed = 0

    while True:
        products = list_indexable_products(
            db=db,
            tenant_id=tenant_id,
            limit=batch_size,
            after_id=after_id,
        )

        if not products:
            break

        # Prepare semantic product text.
        texts = build_products_text(products)

        # Generate normalized product embeddings.
        embeddings = embedding_service.encode(
            texts,
            batch_size=batch_size,
        )

        product_ids = [
            product.id
            for product in products
        ]

        # Add this batch to the isolated tenant index.
        staging_manager.add_products(
            tenant_id=tenant_id,
            product_ids=product_ids,
            embeddings=embeddings,
        )

        product_count += len(products)
        batches_processed += 1

        # Continue after the last product in this batch.
        after_id = products[-1].id

    if product_count == 0:
        raise ValueError(
            f"Tenant {tenant_id} has no active products to index."
        )

    return IndexBuildResult(
        tenant_id=tenant_id,
        product_count=product_count,
        batches_processed=batches_processed,
        index_manager=staging_manager,
    )
