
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


# -------------------------------------------------------------------
# Construction tests
# -------------------------------------------------------------------


def test_create_index(store):
    assert store.dimension == 3
    assert store.ntotal == 0


@pytest.mark.parametrize("dimension", [0, -1])
def test_reject_non_positive_dimension(dimension):
    with pytest.raises(ValueError):
        FaissStore(dimension=dimension)


# -------------------------------------------------------------------
# Vector insertion tests
# -------------------------------------------------------------------


def test_add_vectors(store, vectors, vector_ids):
    store.add(vectors, vector_ids)

    assert store.ntotal == 3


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


@pytest.mark.parametrize(
    "invalid_vectors",
    [
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
        np.empty((0, 3), dtype=np.float32),
        np.array([[1.0, np.nan, 0.0]], dtype=np.float32),
        np.array([[1.0, np.inf, 0.0]], dtype=np.float32),
        np.array([[1.0, -np.inf, 0.0]], dtype=np.float32),
    ],
)
def test_reject_invalid_vector_arrays(store, invalid_vectors):
    with pytest.raises(ValueError):
        store.add(invalid_vectors, np.array([101]))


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


def test_reject_non_integer_vector_ids(store, vectors):
    with pytest.raises(ValueError):
        store.add(
            vectors[:1],
            np.array([101.5]),
        )


def test_reject_negative_vector_ids(store, vectors):
    with pytest.raises(ValueError):
        store.add(
            vectors[:1],
            np.array([-101], dtype=np.int64),
        )


def test_reject_multidimensional_vector_ids(store, vectors):
    with pytest.raises(ValueError):
        store.add(
            vectors[:2],
            np.array([[101, 102]]),
        )


def test_reject_mismatched_vector_and_id_counts(store, vectors):
    with pytest.raises(ValueError):
        store.add(
            vectors[:2],
            np.array([101]),
        )


# -------------------------------------------------------------------
# Search tests
# -------------------------------------------------------------------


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


def test_search_supports_multiple_queries(store, vectors, vector_ids):
    store.add(vectors, vector_ids)

    queries = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )

    scores, ids = store.search(queries, k=1)

    assert scores.shape == (2, 1)
    assert ids.shape == (2, 1)
    assert ids[0, 0] == 101
    assert ids[1, 0] == 102


def test_search_with_k_larger_than_index_size(store, vectors, vector_ids):
    store.add(vectors, vector_ids)

    scores, ids = store.search(
        np.array([1.0, 0.0, 0.0]),
        k=5,
    )

    assert ids.shape == (1, 5)
    assert set(ids[0, :3]) == {101, 102, 103}
    assert np.all(ids[0, 3:] == -1)

    assert np.all(scores[0,3:]==np.finfo(np.float32).min)


def test_reject_invalid_search_k(store):
    with pytest.raises(ValueError):
        store.search(np.array([1.0, 0.0, 0.0]), k=0)


@pytest.mark.parametrize(
    "invalid_query",
    [
        np.array([1.0, 2.0]),
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0, np.nan, 0.0]),
        np.array([1.0, np.inf, 0.0]),
        np.empty((0, 3), dtype=np.float32),
    ],
)
def test_reject_invalid_search_queries(store, invalid_query):
    with pytest.raises(ValueError):
        store.search(invalid_query)


# -------------------------------------------------------------------
# Removal tests
# -------------------------------------------------------------------


def test_remove_vectors(store, vectors, vector_ids):
    store.add(vectors, vector_ids)

    removed = store.remove(np.array([101]))

    assert removed == 1
    assert store.ntotal == 2


def test_remove_unknown_vector_id(store, vectors, vector_ids):
    store.add(vectors, vector_ids)

    removed = store.remove(np.array([999], dtype=np.int64))

    assert removed == 0
    assert store.ntotal == 3
    assert store.vector_ids == frozenset({101, 102, 103})


def test_remove_empty_ids_returns_zero(store):
    assert store.remove(np.array([], dtype=np.int64)) == 0


def test_reject_multidimensional_removal_ids(store):
    with pytest.raises(ValueError):
        store.remove(np.array([[101, 102]]))


def test_reject_non_integer_removal_ids(store):
    with pytest.raises(ValueError):
        store.remove(np.array([101.5]))


def test_reject_negative_removal_ids(store):
    with pytest.raises(ValueError):
        store.remove(np.array([-101], dtype=np.int64))


def test_reject_duplicate_removal_ids(store):
    with pytest.raises(ValueError):
        store.remove(np.array([101, 101], dtype=np.int64))


def test_reset_index(store, vectors, vector_ids):
    store.add(vectors, vector_ids)
    store.reset()

    assert store.ntotal == 0


# -------------------------------------------------------------------
# Persistence tests
# -------------------------------------------------------------------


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


def test_load_rejects_non_id_map_index(tmp_path):
    index_path = tmp_path / "flat.index"

    flat_index = faiss.IndexFlatIP(3)
    faiss.write_index(flat_index, str(index_path))

    with pytest.raises(ValueError, match="IndexIDMap2"):
        FaissStore.load(index_path)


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
