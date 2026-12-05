
import faiss
import numpy as np
import pytest

from bamo.ml.vector_store.faiss_store import FaissStore


@pytest.fixture
def store():
    return FaissStore(dimension=3)


@pytest.fixture
def vectors():
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


@pytest.fixture
def vector_ids():
    return np.array([101, 102, 103], dtype=np.int64)


def test_create_index(store):
    assert store.dimension == 3
    assert store.ntotal == 0


def test_add_vectors(store, vectors, vector_ids):
    store.add(vectors, vector_ids)

    assert store.ntotal == 3


def test_search_returns_correct_ids(store, vectors, vector_ids):
    store.add(vectors, vector_ids)

    scores, ids = store.search(
        np.array([1.0, 0.0, 0.0]),
        k=2,
    )

    assert ids.shape == (1, 2)
    assert ids[0, 0] == 101
    assert scores[0, 0] == pytest.approx(1.0)


def test_search_returns_cosine_similarity(store, vectors, vector_ids):
    store.add(vectors, vector_ids)

    scores, _ = store.search(
        np.array([1.0, 1.0, 0.0]),
        k=3,
    )

    assert scores[0, 0] == pytest.approx(1 / np.sqrt(2))


def test_reject_wrong_dimension(store):
    with pytest.raises(ValueError):
        store.add(
            np.array([[1.0, 2.0]], dtype=np.float32),
            np.array([101]),
        )


def test_reject_zero_vectors(store):
    with pytest.raises(ValueError):
        store.add(
            np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
            np.array([101]),
        )


def test_reject_duplicate_ids(store, vectors):
    with pytest.raises(ValueError):
        store.add(
            vectors[:2],
            np.array([101, 101]),
        )


def test_reject_existing_ids(store, vectors, vector_ids):
    store.add(vectors[:1], vector_ids[:1])

    with pytest.raises(ValueError):
        store.add(vectors[1:2], vector_ids[:1])


def test_remove_vectors(store, vectors, vector_ids):
    store.add(vectors, vector_ids)

    removed = store.remove(np.array([101]))

    assert removed == 1
    assert store.ntotal == 2


def test_reset_index(store, vectors, vector_ids):
    store.add(vectors, vector_ids)
    store.reset()

    assert store.ntotal == 0


def test_save_and_load_index(tmp_path, vectors, vector_ids):
    store = FaissStore(dimension=3)
    store.add(vectors, vector_ids)

    index_path = tmp_path / "test.index"
    store.save(index_path)

    loaded_store = FaissStore.load(
        index_path,
        expected_dimension=3,
    )

    assert loaded_store.ntotal == 3
    assert loaded_store.dimension == 3

    _, ids = loaded_store.search(
        np.array([1.0, 0.0, 0.0]),
        k=1,
    )

    assert ids[0, 0] == 101


def test_load_rejects_wrong_dimension(tmp_path, vectors, vector_ids):
    store = FaissStore(dimension=3)
    store.add(vectors, vector_ids)

    index_path = tmp_path / "test.index"
    store.save(index_path)

    with pytest.raises(ValueError):
        FaissStore.load(index_path, expected_dimension=384)


def test_load_missing_file_raises_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        FaissStore.load(tmp_path / "missing.index")


def test_reject_invalid_search_k(store):
    with pytest.raises(ValueError):
        store.search(np.array([1.0, 0.0, 0.0]), k=0)


# -------------------------------------------------------------------
# Vector ID integrity tests
# -------------------------------------------------------------------


def test_vector_ids_returns_stored_ids(store, vectors, vector_ids):
    store.add(vectors, vector_ids)

    assert store.vector_ids == frozenset({101, 102, 103})


def test_vector_ids_updates_after_removal(store, vectors, vector_ids):
    store.add(vectors, vector_ids)

    store.remove(np.array([102], dtype=np.int64))

    assert store.vector_ids == frozenset({101, 103})


def test_vector_ids_clears_after_reset(store, vectors, vector_ids):
    store.add(vectors, vector_ids)

    store.reset()

    assert store.vector_ids == frozenset()


def test_vector_ids_returns_immutable_snapshot(
    store,
    vectors,
    vector_ids,
):
    store.add(vectors, vector_ids)

    returned_ids = store.vector_ids

    with pytest.raises(AttributeError):
        returned_ids.add(104)

    assert store.vector_ids == frozenset({101, 102, 103})


def test_vector_ids_are_restored_after_loading(
    tmp_path,
    vectors,
    vector_ids,
):
    store = FaissStore(dimension=3)
    store.add(vectors, vector_ids)

    index_path = tmp_path / "test.index"
    store.save(index_path)

    loaded_store = FaissStore.load(index_path)

    assert loaded_store.vector_ids == frozenset({101, 102, 103})
