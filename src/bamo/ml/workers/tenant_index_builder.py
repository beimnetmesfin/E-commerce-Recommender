
import logging
from pathlib import Path
from uuid import UUID

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from bamo.database.models.product import Product
from bamo.ml.embeddings.service import EmbeddingService
from bamo.ml.feature_engineering.product_text import build_product_text
from bamo.ml.vector_store.index_manager import IndexManager
from bamo.ml.workers.tenant_lock import acquire_tenant_lock


logger = logging.getLogger(__name__)


class TenantIndexBuilder:
    """
    Build or completely rebuild a tenant's FAISS product index.

    Products are fetched from the database in batches. Their text is
    converted into embeddings, then the tenant's index is replaced
    only after all products have been processed successfully.

    The caller must commit or roll back the database transaction
    after this method returns or raises. The transaction-scoped
    tenant advisory lock remains held until then.
    """

    def __init__(
        self,
        embedding_service: EmbeddingService,
        index_manager: IndexManager,
        product_batch_size: int = 500,
        embedding_batch_size: int = 32,
    ) -> None:
        if product_batch_size <= 0:
            raise ValueError("Product batch size must be positive.")

        if embedding_batch_size <= 0:
            raise ValueError("Embedding batch size must be positive.")

        if embedding_service.dimension != index_manager.dimension:
            raise ValueError(
                "Embedding service dimension does not match "
                "the index manager dimension."
            )

        self.embedding_service = embedding_service
        self.index_manager = index_manager
        self.product_batch_size = product_batch_size
        self.embedding_batch_size = embedding_batch_size

    def build_tenant_index(
        self,
        db: Session,
        tenant_id: UUID,
    ) -> Path:
        """
        Build a complete index containing the tenant's active products.

        Only products belonging to the specified tenant are included.

        Returns:
            Path to the persisted tenant index snapshot.

        Important:
            The caller must commit or roll back the database session
            to release the tenant advisory lock.
        """

        if not isinstance(tenant_id, UUID):
            tenant_id = UUID(str(tenant_id))

        # Prevent concurrent incremental updates or rebuilds
        # from modifying this tenant's index during the build.
        acquire_tenant_lock(db, tenant_id)

        product_ids: list[UUID] = []
        embedding_chunks: list[np.ndarray] = []

        last_product_id: UUID | None = None

        logger.info(
            "Starting full index build for tenant %s.",
            tenant_id,
        )

        while True:
            statement = (
                select(Product)
                .where(
                    Product.tenant_id == tenant_id,
                    Product.is_active.is_(True),
                )
                .order_by(Product.id.asc())
                .limit(self.product_batch_size)
            )

            # Keyset pagination: fetch products after the last
            # product from the previous batch.
            if last_product_id is not None:
                statement = statement.where(
                    Product.id > last_product_id
                )

            products = list(db.scalars(statement).all())

            if not products:
                break

            last_product_id = products[-1].id

            batch_ids = [
                UUID(str(product.id))
                for product in products
            ]

            product_texts = [
                build_product_text(product)
                for product in products
            ]

            # Generate embeddings in smaller batches.
            for start in range(
                0,
                len(product_texts),
                self.embedding_batch_size,
            ):
                text_batch = product_texts[
                    start:start + self.embedding_batch_size
                ]

                embeddings = self.embedding_service.encode(
                    text_batch,
                    batch_size=self.embedding_batch_size,
                )

                embedding_chunks.append(
                    np.asarray(embeddings, dtype=np.float32)
                )

            product_ids.extend(batch_ids)

            logger.info(
                "Processed %s products for tenant %s.",
                len(product_ids),
                tenant_id,
            )

        # Support tenants that do not have any active products.
        if embedding_chunks:
            all_embeddings = np.concatenate(
                embedding_chunks,
                axis=0,
            )
        else:
            all_embeddings = np.empty(
                (0, self.index_manager.dimension),
                dtype=np.float32,
            )

        # Defensive validation before replacing the existing index.
        expected_shape = (
            len(product_ids),
            self.index_manager.dimension,
        )

        if all_embeddings.shape != expected_shape:
            raise ValueError(
                "Generated embedding shape does not match the "
                f"expected shape. Expected {expected_shape}, "
                f"received {all_embeddings.shape}."
            )

        if not np.isfinite(all_embeddings).all():
            raise ValueError(
                "Generated embeddings contain non-finite values."
            )

        # Replace the old index only after the complete new index
        # has been generated and validated.
        snapshot_path = self.index_manager.replace_tenant_index(
            tenant_id,
            product_ids,
            all_embeddings,
        )

        logger.info(
            "Completed full index build for tenant %s. "
            "Indexed %s active products.",
            tenant_id,
            len(product_ids),
        )

        return snapshot_path
