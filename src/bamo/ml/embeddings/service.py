from collections import OrderedDict
from hashlib import sha256
from threading import RLock
from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingService:
    """
    Generate normalized product text embeddings.

    A bounded, tenant-scoped cache can reuse product embeddings when
    building customer preference profiles.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        expected_dimension: int = 384,
        product_cache_max_entries: int = 10_000,
    ) -> None:
        if expected_dimension <= 0:
            raise ValueError("Expected dimension must be positive.")

        if (
            not isinstance(product_cache_max_entries, int)
            or isinstance(product_cache_max_entries, bool)
            or product_cache_max_entries <= 0
        ):
            raise ValueError(
                "Product cache maximum entries must be a positive integer."
            )

        self.model_name = model_name
        self.expected_dimension = expected_dimension

        self.model = SentenceTransformer(model_name)

        actual_dimension = self.model.get_embedding_dimension()

        if actual_dimension != expected_dimension:
            raise ValueError(
                f"Model dimension mismatch: expected "
                f"{expected_dimension}, got {actual_dimension}."
            )

        self.product_cache_max_entries = product_cache_max_entries
        self._product_embedding_cache: OrderedDict[
            bytes, np.ndarray
        ] = OrderedDict()
        self._product_cache_lock = RLock()

    @property
    def dimension(self) -> int:
        return self.expected_dimension

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
    ) -> np.ndarray:
        """Generate normalized embeddings without using the product cache."""

        if not texts:
            raise ValueError("At least one text is required.")

        if batch_size <= 0:
            raise ValueError("Batch size must be positive.")

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Every input must be a non-empty string.")

        embeddings = self.model.encode(
            list(texts),
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        embeddings = np.asarray(embeddings, dtype=np.float32)

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a two-dimensional array.")

        if embeddings.shape != (len(texts), self.expected_dimension):
            raise ValueError(
                f"Unexpected embedding shape: {embeddings.shape}."
            )

        if not np.isfinite(embeddings).all():
            raise ValueError("Embeddings contain invalid numeric values.")

        return embeddings

    @staticmethod
    def _product_cache_key(tenant_id: str, text: str) -> bytes:
        """Create a tenant-scoped key without retaining raw product text."""

        digest = sha256()
        digest.update(tenant_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(text.encode("utf-8"))
        return digest.digest()

    def encode_cached_product_texts(
        self,
        texts: Sequence[str],
        tenant_id: str,
        batch_size: int = 32,
    ) -> np.ndarray:
        """
        Encode product texts with a bounded, tenant-scoped LRU cache.

        Cache lookup and insertion are protected by a lock. Model inference
        happens outside the lock so different requests are not forced to
        wait for the entire inference batch.
        """

        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("A non-empty tenant ID is required.")

        if not texts:
            raise ValueError("At least one text is required.")

        if batch_size <= 0:
            raise ValueError("Batch size must be positive.")

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Every input must be a non-empty string.")

        normalized_tenant_id = tenant_id.strip()
        keys = [
            self._product_cache_key(normalized_tenant_id, text)
            for text in texts
        ]

        resolved: dict[bytes, np.ndarray] = {}
        missing_texts: list[str] = []
        missing_keys: list[bytes] = []
        seen_missing: set[bytes] = set()

        with self._product_cache_lock:
            for key, text in zip(keys, texts):
                cached = self._product_embedding_cache.get(key)

                if cached is not None:
                    self._product_embedding_cache.move_to_end(key)
                    resolved[key] = cached.copy()
                elif key not in seen_missing:
                    seen_missing.add(key)
                    missing_keys.append(key)
                    missing_texts.append(text)

        if missing_texts:
            encoded = self.encode(
                missing_texts,
                batch_size=batch_size,
            )

            for key, vector in zip(missing_keys, encoded):
                resolved[key] = vector.copy()

            with self._product_cache_lock:
                for key, vector in zip(missing_keys, encoded):
                    if key in self._product_embedding_cache:
                        self._product_embedding_cache.move_to_end(key)
                        continue

                    self._product_embedding_cache[key] = vector.copy()

                    while (
                        len(self._product_embedding_cache)
                        > self.product_cache_max_entries
                    ):
                        self._product_embedding_cache.popitem(last=False)

        result = np.stack(
            [resolved[key] for key in keys],
            axis=0,
        ).astype(np.float32, copy=False)

        return result
