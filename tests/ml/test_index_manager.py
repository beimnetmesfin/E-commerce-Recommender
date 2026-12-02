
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
