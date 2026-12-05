import os
from functools import lru_cache

from bamo.ml.embeddings.service import EmbeddingService
from bamo.ml.vector_store.index_manager import IndexManager
from bamo.ml.workers.tenant_index_builder import TenantIndexBuilder


@lru_cache(maxsize=1)
def get_tenant_index_builder() -> TenantIndexBuilder:
    """
    Return the shared tenant index builder for this API process.

    The embedding model is initialized only when this dependency
    is first requested, not when the API module is imported.
    """

    embedding_service = EmbeddingService()

    index_manager = IndexManager(
        dimension=embedding_service.dimension,
        storage_dir=os.getenv(
            "BAMO_INDEX_STORAGE_DIR",
            "models/tenant_indexes",
        ),
    )

    return TenantIndexBuilder(
        embedding_service=embedding_service,
        index_manager=index_manager,
    )