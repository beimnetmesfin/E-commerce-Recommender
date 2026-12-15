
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


@pytest.fixture
def product_id():
    return uuid4()


# ---------------------------------------------------------
# CONSTRUCTOR VALIDATION
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "dimension",
    [
        0,
        -1,
        -384,
        3.5,
        True,
        False,
        "3",
        None,
    ],
)
def test_constructor_rejects_invalid_dimensions(
    tmp_path,
    dimension,
):
    with pytest.raises(ValueError, match="positive integer"):
        IndexManager(
            dimension=dimension,
            storage_dir=tmp_path,
        )


def test_constructor_accepts_valid_dimension(tmp_path):
    manager = IndexManager(
        dimension=3,
        storage_dir=tmp_path,
    )

    assert manager.dimension == 3
    assert manager.storage_dir == tmp_path


# ---------------------------------------------------------
# PRODUCT COUNT
# ---------------------------------------------------------

def test_get_product_count_returns_zero_for_empty_index(
    manager,
    tenant_id,
    product_id,
):
    manager.add_products(
        tenant_id,
        [product_id],
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
    )

    assert manager.get_product_count(tenant_id) == 1


def test_get_product_count_returns_correct_count(
    manager,
    tenant_id,
):
    product_ids = [uuid4(), uuid4(), uuid4()]

    embeddings = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )

    manager.add_products(
        tenant_id,
        product_ids,
        embeddings,
    )

    assert manager.get_product_count(tenant_id) == 3


def test_get_product_count_rejects_unloaded_tenant(
    manager,
    tenant_id,
):
    with pytest.raises(KeyError, match="No index is loaded"):
        manager.get_product_count(tenant_id)


def test_get_product_count_rejects_invalid_tenant_uuid(
    manager,
):
    with pytest.raises(ValueError, match="Invalid tenant ID"):
        manager.get_product_count("invalid-uuid")


# ---------------------------------------------------------
# PRODUCT BATCH VALIDATION
# ---------------------------------------------------------

def test_add_products_rejects_empty_product_ids(
    manager,
    tenant_id,
):
    with pytest.raises(
        ValueError,
        match="At least one product ID is required",
    ):
        manager.add_products(
            tenant_id,
            [],
            np.empty((0, 3), dtype=np.float32),
        )

    assert manager.is_tenant_loaded(tenant_id) is False


def test_add_products_rejects_non_two_dimensional_embeddings(
    manager,
    tenant_id,
    product_id,
):
    with pytest.raises(
        ValueError,
        match="two-dimensional",
    ):
        manager.add_products(
            tenant_id,
            [product_id],
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
        )

    assert manager.is_tenant_loaded(tenant_id) is False


@pytest.mark.parametrize(
    "invalid_value",
    [
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_add_products_rejects_non_finite_embeddings(
    manager,
    tenant_id,
    product_id,
    invalid_value,
):
    embeddings = np.array(
        [[1.0, 0.0, invalid_value]],
        dtype=np.float32,
    )

    with pytest.raises(
        ValueError,
        match="invalid numeric values",
    ):
        manager.add_products(
            tenant_id,
            [product_id],
            embeddings,
        )

    assert manager.is_tenant_loaded(tenant_id) is False


# ---------------------------------------------------------
# SEARCH EDGE CASES
# ---------------------------------------------------------

def test_search_returns_empty_list_for_empty_tenant_index(
    manager,
    tenant_id,
):
    manager.replace_tenant_index(
        tenant_id,
        [],
        np.empty((0, 3), dtype=np.float32),
    )

    results = manager.search(
        tenant_id,
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
        k=5,
    )

    assert results == []


# ---------------------------------------------------------
# REMOVE VALIDATION
# ---------------------------------------------------------

def test_remove_products_rejects_duplicate_product_ids(
    manager,
    tenant_id,
    product_id,
):
    manager.add_products(
        tenant_id,
        [product_id],
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
    )

    with pytest.raises(
        ValueError,
        match="Duplicate product UUIDs",
    ):
        manager.remove_products(
            tenant_id,
            [product_id, product_id],
        )

    assert manager.get_product_count(tenant_id) == 1


def test_remove_products_rejects_unloaded_tenant(
    manager,
    tenant_id,
):
    with pytest.raises(KeyError, match="No index is loaded"):
        manager.remove_products(
            tenant_id,
            [uuid4()],
        )


def test_remove_products_rejects_invalid_product_uuid(
    manager,
    tenant_id,
):
    with pytest.raises(ValueError, match="Invalid product ID"):
        manager.remove_products(
            tenant_id,
            ["invalid-uuid"],
        )


# ---------------------------------------------------------
# LOAD VALIDATION
# ---------------------------------------------------------

def test_load_tenant_rejects_already_loaded_tenant(
    manager,
    tenant_id,
    product_id,
):
    manager.add_products(
        tenant_id,
        [product_id],
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
    )

    manager.save_tenant(tenant_id)

    with pytest.raises(
        ValueError,
        match="already loaded",
    ):
        manager.load_tenant(tenant_id)

    assert manager.get_product_count(tenant_id) == 1
