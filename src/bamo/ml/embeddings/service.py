
from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingService:
    """
    Generate normalized product text embeddings.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        expected_dimension: int = 384,
    ) -> None:
        if expected_dimension <= 0:
            raise ValueError("Expected dimension must be positive.")

        self.model_name = model_name
        self.expected_dimension = expected_dimension

        self.model = SentenceTransformer(model_name)

        actual_dimension = self.model.get_embedding_dimension()

        if actual_dimension != expected_dimension:
            raise ValueError(
                f"Model dimension mismatch: expected "
                f"{expected_dimension}, got {actual_dimension}."
            )

    @property
    def dimension(self) -> int:
        return self.expected_dimension

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
    ) -> np.ndarray:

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
