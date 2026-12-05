
import json
from uuid import uuid4

import numpy as np
import pytest

from bamo.ml.vector_store.index_manager import IndexManager


@pytest.fixture
def manager(tmp_path):
    return IndexManager(
        dimension=3,
        storage_dir=tmp_path,
    )


@pytest.fixture
def tenant_a():
    return uuid4()


@pytest.fixture
def tenant_b():
    return uuid4()


@pytest.fixture
def products():
    return [uuid4(), uuid4(), uuid4()]


@pytest.fixture
def embeddings():
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


# ---------------------------------------------------------
# ADD PRODUCTS
# ---------------------------------------------------------

def test_add_products(manager, tenant_a, products, embeddings):
    manager.add_products(tenant_a, products, embeddings)

    assert manager.is_tenant_loaded(tenant_a)


def test_search_returns_product_uuids(
    manager, tenant_a, products, embeddings
):
    manager.add_products(tenant_a, products, embeddings)

    results = manager.search(
        tenant_a,
        np.array([1.0, 0.0, 0.0]),
        k=2,
    )

    assert results[0][0][0] == products[0]
    assert results[0][0][1] == pytest.approx(1.0)


def test_tenant_indexes_are_isolated(
    manager, tenant_a, tenant_b
):
    product_a = uuid4()
    product_b = uuid4()

    manager.add_products(
        tenant_a,
        [product_a],
        np.array([[1.0, 0.0, 0.0]]),
    )

    manager.add_products(
        tenant_b,
        [product_b],
        np.array([[0.0, 1.0, 0.0]]),
    )

    results_a = manager.search(
        tenant_a,
        np.array([1.0, 0.0, 0.0]),
        k=5,
    )

    results_b = manager.search(
        tenant_b,
        np.array([1.0, 0.0, 0.0]),
        k=5,
    )

    assert results_a[0][0][0] == product_a
    assert results_b[0][0][0] == product_b
    assert all(item[0] != product_a for item in results_b[0])


def test_duplicate_products_are_rejected(
    manager, tenant_a, products, embeddings
):
    manager.add_products(
        tenant_a,
        products[:1],
        embeddings[:1],
    )

    with pytest.raises(ValueError):
        manager.add_products(
            tenant_a,
            products[:1],
            embeddings[:1],
        )


def test_duplicate_ids_in_batch_are_rejected(
    manager, tenant_a, embeddings
):
    product_id = uuid4()

    with pytest.raises(ValueError):
        manager.add_products(
            tenant_a,
            [product_id, product_id],
            embeddings[:2],
        )


def test_product_embedding_count_must_match(
    manager, tenant_a, products, embeddings
):
    with pytest.raises(ValueError):
        manager.add_products(
            tenant_a,
            products,
            embeddings[:2],
        )


def test_invalid_product_uuid_is_rejected(
    manager, tenant_a, embeddings
):
    with pytest.raises(ValueError):
        manager.add_products(
            tenant_a,
            ["invalid-uuid"],
            embeddings[:1],
        )


def test_search_unknown_tenant_raises_error(
    manager, tenant_a
):
    with pytest.raises(KeyError):
        manager.search(
            tenant_a,
            np.array([1.0, 0.0, 0.0]),
        )


# ---------------------------------------------------------
# UPSERT PRODUCTS
# ---------------------------------------------------------

def test_upsert_inserts_new_product(
    manager, tenant_a
):
    product_id = uuid4()

    manager.upsert_products(
        tenant_a,
        [product_id],
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
    )

    results = manager.search(
        tenant_a,
        np.array([1.0, 0.0, 0.0]),
        k=1,
    )

    assert results[0][0][0] == product_id
    assert results[0][0][1] == pytest.approx(1.0)


def test_upsert_replaces_existing_product_embedding(
    manager, tenant_a
):
    product_id = uuid4()

    manager.add_products(
        tenant_a,
        [product_id],
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
    )

    manager.upsert_products(
        tenant_a,
        [product_id],
        np.array([[0.0, 1.0, 0.0]], dtype=np.float32),
    )

    new_results = manager.search(
        tenant_a,
        np.array([0.0, 1.0, 0.0]),
        k=1,
    )

    assert new_results[0][0][0] == product_id
    assert new_results[0][0][1] == pytest.approx(1.0)

    old_results = manager.search(
        tenant_a,
        np.array([1.0, 0.0, 0.0]),
        k=1,
    )

    assert old_results[0][0][0] == product_id
    assert old_results[0][0][1] == pytest.approx(0.0)

    tenant_index = manager._tenant_indexes[tenant_a]

    assert tenant_index.store.ntotal == 1
    assert len(tenant_index.product_to_vector_id) == 1
    assert len(tenant_index.vector_to_product_id) == 1


def test_upsert_handles_existing_and_new_products(
    manager, tenant_a
):
    existing_product = uuid4()
    new_product = uuid4()

    manager.add_products(
        tenant_a,
        [existing_product],
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
    )

    manager.upsert_products(
        tenant_a,
        [existing_product, new_product],
        np.array(
            [
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        ),
    )

    results = manager.search(
        tenant_a,
        np.array([0.0, 1.0, 0.0]),
        k=2,
    )

    returned_products = [
        result[0]
        for result in results[0]
    ]

    assert existing_product in returned_products
    assert new_product in manager._tenant_indexes[
        tenant_a
    ].product_to_vector_id


def test_upsert_does_not_allow_duplicate_product_ids(
    manager, tenant_a
):
    product_id = uuid4()

    with pytest.raises(ValueError):
        manager.upsert_products(
            tenant_a,
            [product_id, product_id],
            np.array(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                ],
                dtype=np.float32,
            ),
        )


def test_upsert_invalid_embedding_does_not_corrupt_index(
    manager, tenant_a
):
    product_id = uuid4()

    manager.add_products(
        tenant_a,
        [product_id],
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
    )

    with pytest.raises(ValueError):
        manager.upsert_products(
            tenant_a,
            [product_id],
            np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
        )

    results = manager.search(
        tenant_a,
        np.array([1.0, 0.0, 0.0]),
        k=1,
    )

    assert results[0][0][0] == product_id
    assert results[0][0][1] == pytest.approx(1.0)


def test_upsert_rejects_wrong_embedding_dimension(
    manager, tenant_a
):
    product_id = uuid4()

    with pytest.raises(ValueError):
        manager.upsert_products(
            tenant_a,
            [product_id],
            np.array([[1.0, 0.0]], dtype=np.float32),
        )

    assert manager.is_tenant_loaded(tenant_a) is False


def test_upsert_preserves_tenant_isolation(
    manager, tenant_a, tenant_b
):
    product_a = uuid4()
    product_b = uuid4()

    manager.upsert_products(
        tenant_a,
        [product_a],
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
    )

    manager.upsert_products(
        tenant_b,
        [product_b],
        np.array([[0.0, 1.0, 0.0]], dtype=np.float32),
    )

    results_a = manager.search(
        tenant_a,
        np.array([1.0, 0.0, 0.0]),
        k=5,
    )

    results_b = manager.search(
        tenant_b,
        np.array([1.0, 0.0, 0.0]),
        k=5,
    )

    assert results_a[0][0][0] == product_a
    assert all(item[0] != product_a for item in results_b[0])


def test_upsert_save_and_load_tenant(
    manager, tenant_a
):
    product_id = uuid4()

    manager.upsert_products(
        tenant_a,
        [product_id],
        np.array([[0.0, 1.0, 0.0]], dtype=np.float32),
    )

    manager.save_tenant(tenant_a)
    manager.unload_tenant(tenant_a)
    manager.load_tenant(tenant_a)

    results = manager.search(
        tenant_a,
        np.array([0.0, 1.0, 0.0]),
        k=1,
    )

    assert results[0][0][0] == product_id
    assert results[0][0][1] == pytest.approx(1.0)


# ---------------------------------------------------------
# REMOVE PRODUCTS
# ---------------------------------------------------------

def test_remove_products(
    manager, tenant_a, products, embeddings
):
    manager.add_products(tenant_a, products, embeddings)

    removed = manager.remove_products(
        tenant_a,
        [products[0]],
    )

    assert removed == 1

    results = manager.search(
        tenant_a,
        np.array([1.0, 0.0, 0.0]),
        k=3,
    )

    assert all(item[0] != products[0] for item in results[0])


def test_remove_unknown_product_returns_zero(
    manager, tenant_a, products, embeddings
):
    manager.add_products(tenant_a, products, embeddings)

    assert manager.remove_products(
        tenant_a,
        [uuid4()],
    ) == 0


# ---------------------------------------------------------
# SAVE AND LOAD
# ---------------------------------------------------------

def test_save_and_load_tenant(
    manager, tenant_a, products, embeddings
):
    manager.add_products(tenant_a, products, embeddings)

    manager.save_tenant(tenant_a)
    manager.unload_tenant(tenant_a)

    assert not manager.is_tenant_loaded(tenant_a)

    manager.load_tenant(tenant_a)

    assert manager.is_tenant_loaded(tenant_a)

    results = manager.search(
        tenant_a,
        np.array([1.0, 0.0, 0.0]),
        k=1,
    )

    assert results[0][0][0] == products[0]


def test_save_unknown_tenant_raises_error(
    manager, tenant_a
):
    with pytest.raises(KeyError):
        manager.save_tenant(tenant_a)


def test_load_missing_tenant_raises_error(
    manager, tenant_a
):
    with pytest.raises(FileNotFoundError):
        manager.load_tenant(tenant_a)


def test_unload_unknown_tenant_raises_error(
    manager, tenant_a
):
    with pytest.raises(KeyError):
        manager.unload_tenant(tenant_a)


# ---------------------------------------------------------
# FULL TENANT INDEX REPLACEMENT
# ---------------------------------------------------------

def test_replace_tenant_index_replaces_all_existing_products(
    manager, tenant_a
):
    old_product = uuid4()
    new_products = [uuid4(), uuid4()]

    manager.add_products(
        tenant_a,
        [old_product],
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
    )

    manager.replace_tenant_index(
        tenant_a,
        new_products,
        np.array(
            [
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        ),
    )

    tenant_index = manager._tenant_indexes[tenant_a]

    assert tenant_index.store.ntotal == 2
    assert set(tenant_index.product_to_vector_id) == set(new_products)

    results = manager.search(
        tenant_a,
        np.array([0.0, 1.0, 0.0]),
        k=5,
    )

    returned_products = {
        product_id
        for product_id, _ in results[0]
    }

    assert old_product not in returned_products
    assert set(new_products).issubset(returned_products)


def test_replace_tenant_index_preserves_old_index_on_invalid_embeddings(
    manager, tenant_a
):
    old_product = uuid4()
    new_product = uuid4()

    manager.add_products(
        tenant_a,
        [old_product],
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
    )

    with pytest.raises(ValueError):
        manager.replace_tenant_index(
            tenant_a,
            [new_product],
            np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
        )

    results = manager.search(
        tenant_a,
        np.array([1.0, 0.0, 0.0]),
        k=1,
    )

    assert results[0][0][0] == old_product
    assert manager._tenant_indexes[tenant_a].store.ntotal == 1


def test_replace_tenant_index_persists_new_index(
    manager, tenant_a
):
    old_product = uuid4()
    new_product = uuid4()

    manager.add_products(
        tenant_a,
        [old_product],
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
    )

    manager.replace_tenant_index(
        tenant_a,
        [new_product],
        np.array([[0.0, 1.0, 0.0]], dtype=np.float32),
    )

    manager.unload_tenant(tenant_a)
    manager.load_tenant(tenant_a)

    results = manager.search(
        tenant_a,
        np.array([0.0, 1.0, 0.0]),
        k=1,
    )

    assert results[0][0][0] == new_product


# ---------------------------------------------------------
# PERSISTENCE INTEGRITY
# ---------------------------------------------------------

def test_load_rejects_mismatched_faiss_and_mapping_ids(
    manager,
    tenant_a,
    products,
    embeddings,
    tmp_path,
):
    manager.add_products(tenant_a, products, embeddings)
    manager.save_tenant(tenant_a)
    manager.unload_tenant(tenant_a)

    tenant_dir = tmp_path / str(tenant_a)
    manifest_path = tenant_dir / "manifest.json"

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    snapshot_dir = tenant_dir / manifest["generation"]
    mapping_path = snapshot_dir / "mapping.json"

    mapping = json.loads(
        mapping_path.read_text(encoding="utf-8")
    )

    mapping["products"][1]["vector_id"] = 0

    mapping_path.write_text(
        json.dumps(mapping, indent=2),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="FAISS index and product mapping IDs differ",
    ):
        manager.load_tenant(tenant_a)

    assert manager.is_tenant_loaded(tenant_a) is False


def test_load_rejects_duplicate_product_ids_in_mapping(
    manager,
    tenant_a,
    products,
    embeddings,
    tmp_path,
):
    manager.add_products(tenant_a, products, embeddings)
    manager.save_tenant(tenant_a)
    manager.unload_tenant(tenant_a)

    tenant_dir = tmp_path / str(tenant_a)
    manifest_path = tenant_dir / "manifest.json"

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    snapshot_dir = tenant_dir / manifest["generation"]
    mapping_path = snapshot_dir / "mapping.json"

    mapping = json.loads(
        mapping_path.read_text(encoding="utf-8")
    )

    # Make two mapping records point to the same product UUID.
    mapping["products"][1]["product_id"] = (
        mapping["products"][0]["product_id"]
    )

    mapping_path.write_text(
        json.dumps(mapping, indent=2),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Duplicate saved product UUID",
    ):
        manager.load_tenant(tenant_a)

    assert manager.is_tenant_loaded(tenant_a) is False
