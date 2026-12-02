
import numpy as np
import pytest

from bamo.ml.embeddings.service import EmbeddingService


class FakeModel:
    def get_embedding_dimension(self):
        return 384

    def encode(self, texts, **kwargs):
        embeddings = np.ones((len(texts), 384), dtype=np.float32)
        embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings


@pytest.fixture
def embedding_service(monkeypatch):
    monkeypatch.setattr(
        "bamo.ml.embeddings.service.SentenceTransformer",
        lambda model_name: FakeModel(),
    )

    return EmbeddingService()


def test_model_dimension(embedding_service):
    assert embedding_service.dimension == 384


def test_encode_returns_float32(embedding_service):
    result = embedding_service.encode(["Wireless headphones"])

    assert result.dtype == np.float32
    assert result.shape == (1, 384)


def test_encode_multiple_texts(embedding_service):
    result = embedding_service.encode(
        ["Wireless headphones", "Gaming laptop"]
    )

    assert result.shape == (2, 384)


def test_embeddings_are_normalized(embedding_service):
    result = embedding_service.encode(["Wireless headphones"])

    norms = np.linalg.norm(result, axis=1)

    assert np.allclose(norms, 1.0)


def test_empty_text_list_raises_error(embedding_service):
    with pytest.raises(ValueError):
        embedding_service.encode([])


def test_empty_string_raises_error(embedding_service):
    with pytest.raises(ValueError):
        embedding_service.encode([""])


def test_invalid_batch_size_raises_error(embedding_service):
    with pytest.raises(ValueError):
        embedding_service.encode(["Laptop"], batch_size=0)


def test_invalid_dimension_raises_error():
    with pytest.raises(ValueError):
        EmbeddingService(expected_dimension=768)
