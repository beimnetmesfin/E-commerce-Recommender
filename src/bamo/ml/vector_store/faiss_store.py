
from pathlib import Path
from threading import RLock

import faiss
import numpy as np


class FaissStore:
    """
    Manage a FAISS inner-product vector index.

    Embeddings are normalized before insertion and search.
    Therefore, inner-product scores represent cosine similarity.

    Product UUID-to-integer mapping is handled by the index manager,
    not by this class.
    """

    def __init__(self, dimension: int) -> None:
        if dimension <= 0:
            raise ValueError("Vector dimension must be positive.")

        self._dimension = dimension
        self._index = faiss.IndexIDMap2(
            faiss.IndexFlatIP(dimension)
        )
        self._vector_ids: set[int] = set()
        self._lock = RLock()

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def ntotal(self) -> int:
        with self._lock:
            return self._index.ntotal

    @property
    def vector_ids(self) -> frozenset[int]:
        """Return an immutable snapshot of stored vector IDs."""
        with self._lock:
            return frozenset(self._vector_ids)

    @staticmethod
    def _normalize_vectors(
        vectors: np.ndarray,
        dimension: int,
    ) -> np.ndarray:
        """Validate and normalize a two-dimensional vector array."""

        vectors = np.asarray(vectors, dtype=np.float32)

        if vectors.ndim != 2:
            raise ValueError("Vectors must be a two-dimensional array.")

        if vectors.shape[1] != dimension:
            raise ValueError(
                f"Expected dimension {dimension}, "
                f"received {vectors.shape[1]}."
            )

        if vectors.shape[0] == 0:
            raise ValueError("At least one vector is required.")

        if not np.isfinite(vectors).all():
            raise ValueError("Vectors contain invalid numeric values.")

        vectors = np.ascontiguousarray(vectors)

        norms = np.linalg.norm(vectors, axis=1)

        if np.any(norms == 0):
            raise ValueError("Zero vectors cannot be normalized.")

        faiss.normalize_L2(vectors)

        return vectors

    def add(
        self,
        vectors: np.ndarray,
        vector_ids: np.ndarray,
    ) -> None:
        """Add normalized vectors using unique integer identifiers."""

        vectors = self._normalize_vectors(
            vectors,
            self._dimension,
        )

        raw_ids = np.asarray(vector_ids)

        if raw_ids.ndim != 1:
            raise ValueError("Vector IDs must be one-dimensional.")

        if not np.issubdtype(raw_ids.dtype, np.integer):
            raise ValueError("Vector IDs must contain integers.")

        if len(raw_ids) != len(vectors):
            raise ValueError(
                "The number of IDs must match the number of vectors."
            )

        if len(raw_ids) == 0:
            raise ValueError("At least one vector ID is required.")

        ids = np.ascontiguousarray(raw_ids, dtype=np.int64)

        if np.any(ids < 0):
            raise ValueError("Vector IDs cannot be negative.")

        if len(np.unique(ids)) != len(ids):
            raise ValueError("Duplicate vector IDs are not allowed.")

        with self._lock:
            existing_ids = self._vector_ids.intersection(
                ids.tolist()
            )

            if existing_ids:
                raise ValueError(
                    f"Vector IDs already exist: {sorted(existing_ids)}"
                )

            self._index.add_with_ids(vectors, ids)
            self._vector_ids.update(ids.tolist())

    def search(
        self,
        query_vectors: np.ndarray,
        k: int = 10,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Search for the most similar vectors.

        Returns:
            scores: Similarity scores with shape (queries, k).
            ids: Matching vector IDs with shape (queries, k).
        """

        if k <= 0:
            raise ValueError("Search k must be positive.")

        queries = np.asarray(query_vectors, dtype=np.float32)

        if queries.ndim == 1:
            queries = queries.reshape(1, -1)

        queries = self._normalize_vectors(
            queries,
            self._dimension,
        )

        with self._lock:
            scores, ids = self._index.search(queries, k)

        return scores, ids

    def remove(self, vector_ids: np.ndarray) -> int:
        """Remove vectors by their integer identifiers."""

        raw_ids = np.asarray(vector_ids)

        if raw_ids.ndim != 1:
            raise ValueError("Vector IDs must be one-dimensional.")

        if not np.issubdtype(raw_ids.dtype, np.integer):
            raise ValueError("Vector IDs must contain integers.")

        if np.any(raw_ids < 0):
            raise ValueError("Vector IDs cannot be negative.")

        ids = np.ascontiguousarray(raw_ids, dtype=np.int64)

        if len(ids) == 0:
            return 0

        if len(np.unique(ids)) != len(ids):
            raise ValueError("Duplicate removal IDs are not allowed.")

        with self._lock:
            removed = self._index.remove_ids(ids)

            for vector_id in ids.tolist():
                self._vector_ids.discard(vector_id)

        return int(removed)

    def reset(self) -> None:
        """Remove all vectors from the index."""

        with self._lock:
            self._index.reset()
            self._vector_ids.clear()

    def save(self, path: str | Path) -> None:
        """Save the FAISS index to disk."""

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with self._lock:
            faiss.write_index(self._index, str(path))

    @classmethod
    def load(
        cls,
        path: str | Path,
        expected_dimension: int | None = None,
    ) -> "FaissStore":
        """Load and validate a previously saved FAISS index."""

        path = Path(path)

        if not path.is_file():
            raise FileNotFoundError(
                f"FAISS index does not exist: {path}"
            )

        index = faiss.read_index(str(path))

        if not isinstance(index, faiss.IndexIDMap2):
            raise ValueError(
                "Loaded index must use IndexIDMap2."
            )

        if index.d <= 0:
            raise ValueError("Loaded index has an invalid dimension.")

        if (
            expected_dimension is not None
            and index.d != expected_dimension
        ):
            raise ValueError(
                f"Expected dimension {expected_dimension}, "
                f"received {index.d}."
            )

        store = cls(dimension=index.d)

        with store._lock:
            store._index = index

            stored_ids = faiss.vector_to_array(index.id_map)
            store._vector_ids = set(
                stored_ids.astype(np.int64).tolist()
            )

        return store
