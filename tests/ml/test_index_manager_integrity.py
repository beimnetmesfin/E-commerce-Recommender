
import numpy as np
import pytest
from uuid import uuid4

from bamo.ml.vector_store.index_manager import IndexManager


@pytest.fixture
def manager(tmp_path):
    return IndexManager(
        dimension=3,
        storage_dir=tmp_path,
    )


@pytest.fixture
def tenant_id():
    return uuid4()


def _embedding(values):
    return np.asarray([values], dtype=np.float32)


def _add_existing_product(manager, tenant_id):
    product_id = uuid4()

    manager.add_products(
        tenant_id,
        [product_id],
        _embedding([1.0, 0.0, 0.0]),
    )

    return product_id


# ---------------------------------------------------------
# ADD PRODUCT VECTOR ID OVERFLOW
# ---------------------------------------------------------

def test_add_products_rejects_vector_id_overflow(
    manager,
    tenant_id,
):
    existing_product = _add_existing_product(
        manager,
        tenant_id,
    )

    tenant_index = manager._tenant_indexes[tenant_id]
    tenant_index.next_vector_id = np.iinfo(np.int64).max + 1

    with pytest.raises(
        OverflowError,
        match="FAISS vector ID limit exceeded",
    ):
        manager.add_products(
            tenant_id,
            [uuid4()],
            _embedding([0.0, 1.0, 0.0]),
        )

    assert manager.get_product_count(tenant_id) == 1
    assert existing_product in tenant_index.product_to_vector_id


# ---------------------------------------------------------
# UPSERT VECTOR ID OVERFLOW
# ---------------------------------------------------------

def test_upsert_products_rejects_vector_id_overflow(
    manager,
    tenant_id,
):
    existing_product = _add_existing_product(
        manager,
        tenant_id,
    )

    tenant_index = manager._tenant_indexes[tenant_id]
    tenant_index.next_vector_id = np.iinfo(np.int64).max + 1

    with pytest.raises(
        OverflowError,
        match="FAISS vector ID limit exceeded",
    ):
        manager.upsert_products(
            tenant_id,
            [existing_product],
            _embedding([0.0, 1.0, 0.0]),
        )

    assert manager.get_product_count(tenant_id) == 1

    results = manager.search(
        tenant_id,
        _embedding([1.0, 0.0, 0.0]),
        k=1,
    )

    assert results[0][0][0] == existing_product
    assert results[0][0][1] == pytest.approx(1.0)


# ---------------------------------------------------------
# UPSERT ROLLBACK
# ---------------------------------------------------------

def test_upsert_rolls_back_new_vectors_when_old_vector_removal_fails(
    manager,
    tenant_id,
    monkeypatch,
):
    existing_product = _add_existing_product(
        manager,
        tenant_id,
    )

    tenant_index = manager._tenant_indexes[tenant_id]
    original_remove = tenant_index.store.remove

    call_count = 0

    def fail_first_removal(vector_ids):
        nonlocal call_count
        call_count += 1

        if call_count == 1:
            # Simulate an incomplete removal of the old vector.
            return 0

        # The second call is the rollback of the newly added vector.
        return original_remove(vector_ids)

    monkeypatch.setattr(
        tenant_index.store,
        "remove",
        fail_first_removal,
    )

    with pytest.raises(
        RuntimeError,
        match="FAISS removal count does not match",
    ):
        manager.upsert_products(
            tenant_id,
            [existing_product],
            _embedding([0.0, 1.0, 0.0]),
        )

    assert call_count == 2
    assert tenant_index.store.ntotal == 1
    assert manager.get_product_count(tenant_id) == 1

    # The old mapping must remain unchanged.
    assert len(tenant_index.product_to_vector_id) == 1
    assert len(tenant_index.vector_to_product_id) == 1

    results = manager.search(
        tenant_id,
        _embedding([1.0, 0.0, 0.0]),
        k=1,
    )

    assert results[0][0][0] == existing_product
    assert results[0][0][1] == pytest.approx(1.0)


# ---------------------------------------------------------
# FULL REPLACEMENT VALIDATION
# ---------------------------------------------------------

def test_replace_tenant_index_rejects_duplicate_product_ids(
    manager,
    tenant_id,
):
    product_id = uuid4()

    with pytest.raises(
        ValueError,
        match="Duplicate product UUIDs",
    ):
        manager.replace_tenant_index(
            tenant_id,
            [product_id, product_id],
            np.asarray(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                ],
                dtype=np.float32,
            ),
        )

    assert manager.is_tenant_loaded(tenant_id) is False


def test_replace_tenant_index_rejects_non_two_dimensional_embeddings(
    manager,
    tenant_id,
):
    with pytest.raises(
        ValueError,
        match="two-dimensional",
    ):
        manager.replace_tenant_index(
            tenant_id,
            [uuid4()],
            np.asarray(
                [1.0, 0.0, 0.0],
                dtype=np.float32,
            ),
        )

    assert manager.is_tenant_loaded(tenant_id) is False


@pytest.mark.parametrize(
    "embeddings",
    [
        np.asarray([[1.0, 0.0]], dtype=np.float32),
        np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
        np.asarray([[np.nan, 0.0, 1.0]], dtype=np.float32),
        np.asarray([[np.inf, 0.0, 1.0]], dtype=np.float32),
        np.asarray([[-np.inf, 0.0, 1.0]], dtype=np.float32),
    ],
    ids=[
        "wrong-dimension",
        "wrong-product-count",
        "nan",
        "positive-infinity",
        "negative-infinity",
    ],
)
def test_replace_tenant_index_rejects_invalid_embeddings(
    manager,
    tenant_id,
    embeddings,
):
    with pytest.raises(ValueError):
        manager.replace_tenant_index(
            tenant_id,
            [uuid4()],
            embeddings,
        )

    assert manager.is_tenant_loaded(tenant_id) is False


def test_replace_tenant_index_preserves_old_index_when_persistence_fails(
    manager,
    tenant_id,
    monkeypatch,
):
    old_product = _add_existing_product(
        manager,
        tenant_id,
    )

    def fail_save(self, requested_tenant_id):
        raise OSError("Simulated replacement persistence failure")

    monkeypatch.setattr(
        IndexManager,
        "save_tenant",
        fail_save,
    )

    with pytest.raises(
        OSError,
        match="replacement persistence failure",
    ):
        manager.replace_tenant_index(
            tenant_id,
            [uuid4()],
            _embedding([0.0, 1.0, 0.0]),
        )

    assert manager.get_product_count(tenant_id) == 1

    results = manager.search(
        tenant_id,
        _embedding([1.0, 0.0, 0.0]),
        k=1,
    )

    assert results[0][0][0] == old_product
    assert results[0][0][1] == pytest.approx(1.0)


# ---------------------------------------------------------
# SEARCH MAPPING INTEGRITY
# ---------------------------------------------------------

def test_search_rejects_missing_product_mapping(
    manager,
    tenant_id,
):
    product_id = _add_existing_product(
        manager,
        tenant_id,
    )

    tenant_index = manager._tenant_indexes[tenant_id]

    tenant_index.vector_to_product_id.clear()

    with pytest.raises(
        RuntimeError,
        match="Missing product mapping",
    ):
        manager.search(
            tenant_id,
            _embedding([1.0, 0.0, 0.0]),
            k=1,
        )

    assert product_id in tenant_index.product_to_vector_id


# ---------------------------------------------------------
# REMOVE MAPPING INTEGRITY
# ---------------------------------------------------------

def test_remove_products_preserves_mappings_when_faiss_removes_wrong_count(
    manager,
    tenant_id,
    monkeypatch,
):
    product_id = _add_existing_product(
        manager,
        tenant_id,
    )

    tenant_index = manager._tenant_indexes[tenant_id]
    original_vector_id = tenant_index.product_to_vector_id[product_id]

    def incomplete_remove(vector_ids):
        return 0

    monkeypatch.setattr(
        tenant_index.store,
        "remove",
        incomplete_remove,
    )

    with pytest.raises(
        RuntimeError,
        match="FAISS removal count does not match",
    ):
        manager.remove_products(
            tenant_id,
            [product_id],
        )

    assert tenant_index.store.ntotal == 1
    assert tenant_index.product_to_vector_id[product_id] == original_vector_id
    assert tenant_index.vector_to_product_id[original_vector_id] == product_id
