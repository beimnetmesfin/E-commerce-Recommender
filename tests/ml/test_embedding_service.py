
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

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256


class TrackingFakeModel:
    def __init__(self):
        self.calls = []

    def get_embedding_dimension(self):
        return 384

    def encode(self, texts, **kwargs):
        self.calls.append(list(texts))

        embeddings = []

        for text in texts:
            digest = sha256(text.encode("utf-8")).digest()

            vector = np.asarray(
                [float(digest[index % len(digest)]) + 1.0 for index in range(384)],
                dtype=np.float32,
            )

            vector /= np.linalg.norm(vector)
            embeddings.append(vector)

        return np.stack(embeddings)


@pytest.fixture
def tracking_embedding_service(monkeypatch):
    model = TrackingFakeModel()

    monkeypatch.setattr(
        "bamo.ml.embeddings.service.SentenceTransformer",
        lambda model_name: model,
    )

    service = EmbeddingService()

    return service, model


def test_product_cache_reuses_embedding_for_same_tenant(
    tracking_embedding_service,
):
    service, model = tracking_embedding_service

    first = service.encode_cached_product_texts(
        ["Wireless headphones"],
        tenant_id="tenant-a",
    )

    second = service.encode_cached_product_texts(
        ["Wireless headphones"],
        tenant_id="tenant-a",
    )

    np.testing.assert_array_equal(first, second)
    assert len(model.calls) == 1


def test_product_cache_separates_tenants(
    tracking_embedding_service,
):
    service, model = tracking_embedding_service

    tenant_a = service.encode_cached_product_texts(
        ["Wireless headphones"],
        tenant_id="tenant-a",
    )

    tenant_b = service.encode_cached_product_texts(
        ["Wireless headphones"],
        tenant_id="tenant-b",
    )

    np.testing.assert_array_equal(tenant_a, tenant_b)
    assert len(model.calls) == 2


def test_changed_product_text_creates_new_cache_entry(
    tracking_embedding_service,
):
    service, model = tracking_embedding_service

    original = service.encode_cached_product_texts(
        ["Wireless headphones"],
        tenant_id="tenant-a",
    )

    updated = service.encode_cached_product_texts(
        ["Wireless headphones with noise cancellation"],
        tenant_id="tenant-a",
    )

    assert not np.array_equal(original, updated)
    assert len(model.calls) == 2


def test_product_cache_deduplicates_inputs_and_preserves_order(
    tracking_embedding_service,
):
    service, model = tracking_embedding_service

    result = service.encode_cached_product_texts(
        ["Product A", "Product B", "Product A"],
        tenant_id="tenant-a",
    )

    assert result.shape == (3, 384)
    assert len(model.calls) == 1
    assert model.calls[0] == ["Product A", "Product B"]

    np.testing.assert_array_equal(result[0], result[2])
    assert not np.array_equal(result[0], result[1])


def test_product_cache_evicts_least_recently_used_entries(
    monkeypatch,
):
    model = TrackingFakeModel()

    monkeypatch.setattr(
        "bamo.ml.embeddings.service.SentenceTransformer",
        lambda model_name: model,
    )

    service = EmbeddingService(product_cache_max_entries=2)

    service.encode_cached_product_texts(["A"], tenant_id="tenant-a")
    service.encode_cached_product_texts(["B"], tenant_id="tenant-a")

    # A becomes the most recently used entry.
    service.encode_cached_product_texts(["A"], tenant_id="tenant-a")

    # C evicts B.
    service.encode_cached_product_texts(["C"], tenant_id="tenant-a")

    # B must be encoded again.
    service.encode_cached_product_texts(["B"], tenant_id="tenant-a")

    assert len(model.calls) == 4


def test_product_cache_returns_independent_arrays(
    tracking_embedding_service,
):
    service, _ = tracking_embedding_service

    first = service.encode_cached_product_texts(
        ["Wireless headphones"],
        tenant_id="tenant-a",
    )

    expected = first.copy()
    first[0, :] = 0.0

    second = service.encode_cached_product_texts(
        ["Wireless headphones"],
        tenant_id="tenant-a",
    )

    np.testing.assert_array_equal(second, expected)


def test_product_cache_supports_concurrent_requests(
    tracking_embedding_service,
):
    service, _ = tracking_embedding_service

    def encode():
        return service.encode_cached_product_texts(
            ["Wireless headphones"],
            tenant_id="tenant-a",
        )

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda _: encode(), range(8)))

    for result in results:
        assert result.shape == (1, 384)
        assert np.isfinite(result).all()

    for result in results[1:]:
        np.testing.assert_array_equal(results[0], result)


def test_product_cache_rejects_empty_tenant(
    tracking_embedding_service,
):
    service, _ = tracking_embedding_service

    with pytest.raises(ValueError, match="tenant ID"):
        service.encode_cached_product_texts(
            ["Wireless headphones"],
            tenant_id=" ",
        )


def test_product_cache_rejects_invalid_capacity():
    with pytest.raises(ValueError, match="positive integer"):
        EmbeddingService(product_cache_max_entries=0)

    with pytest.raises(ValueError, match="positive integer"):
        EmbeddingService(product_cache_max_entries=True)
