
import json
from uuid import uuid4

import numpy as np
import pytest

from bamo.ml.vector_store.index_manager import IndexManager


def _add_product(manager, tenant_id, product_id, embedding):
    manager.add_products(
        tenant_id,
        [product_id],
        np.asarray([embedding], dtype=np.float32),
    )


def _search_product_ids(manager, tenant_id):
    results = manager.search(
        tenant_id,
        np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32),
        k=10,
    )

    return {
        product_id
        for product_id, _ in results[0]
    }


def _create_published_index(tmp_path):
    tenant_id = uuid4()
    first_product = uuid4()

    publisher = IndexManager(
        dimension=3,
        storage_dir=tmp_path,
    )

    _add_product(
        publisher,
        tenant_id,
        first_product,
        [1.0, 0.0, 0.0],
    )

    publisher.save_tenant(tenant_id)

    return tenant_id, first_product, publisher


def test_refresh_loads_tenant_when_not_already_loaded(tmp_path):
    tenant_id, product_id, _ = _create_published_index(tmp_path)

    manager = IndexManager(
        dimension=3,
        storage_dir=tmp_path,
    )

    refreshed = manager.refresh_tenant(tenant_id)

    assert refreshed is True
    assert manager.is_tenant_loaded(tenant_id)
    assert manager.get_product_count(tenant_id) == 1
    assert product_id in _search_product_ids(manager, tenant_id)


def test_refresh_returns_false_when_generation_is_unchanged(tmp_path):
    tenant_id, _, _ = _create_published_index(tmp_path)

    manager = IndexManager(
        dimension=3,
        storage_dir=tmp_path,
    )

    assert manager.refresh_tenant(tenant_id) is True

    original_index = manager._tenant_indexes[tenant_id]

    refreshed = manager.refresh_tenant(tenant_id)

    assert refreshed is False
    assert manager._tenant_indexes[tenant_id] is original_index


def test_refresh_loads_new_generation_published_by_another_manager(
    tmp_path,
):
    tenant_id, first_product, publisher = _create_published_index(
        tmp_path
    )

    manager = IndexManager(
        dimension=3,
        storage_dir=tmp_path,
    )

    assert manager.refresh_tenant(tenant_id) is True

    original_generation = manager._tenant_indexes[
        tenant_id
    ].generation

    second_product = uuid4()

    _add_product(
        publisher,
        tenant_id,
        second_product,
        [0.0, 1.0, 0.0],
    )

    publisher.save_tenant(tenant_id)

    refreshed = manager.refresh_tenant(tenant_id)

    assert refreshed is True
    assert manager._tenant_indexes[tenant_id].generation != (
        original_generation
    )
    assert manager.get_product_count(tenant_id) == 2

    returned_products = _search_product_ids(manager, tenant_id)

    assert first_product in returned_products
    assert second_product in returned_products


def test_failed_refresh_preserves_previous_in_memory_index(tmp_path):
    tenant_id, first_product, publisher = _create_published_index(
        tmp_path
    )

    manager = IndexManager(
        dimension=3,
        storage_dir=tmp_path,
    )

    assert manager.refresh_tenant(tenant_id) is True

    original_index = manager._tenant_indexes[tenant_id]

    second_product = uuid4()

    _add_product(
        publisher,
        tenant_id,
        second_product,
        [0.0, 1.0, 0.0],
    )

    new_snapshot = publisher.save_tenant(tenant_id)

    mapping_path = new_snapshot / "mapping.json"
    mapping_path.write_text(
        "{invalid json",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid tenant index metadata"):
        manager.refresh_tenant(tenant_id)

    assert manager._tenant_indexes[tenant_id] is original_index
    assert manager.get_product_count(tenant_id) == 1
    assert _search_product_ids(manager, tenant_id) == {first_product}


def test_refresh_rejects_generation_change_during_snapshot_loading(
    tmp_path,
    monkeypatch,
):
    tenant_id, first_product, publisher = _create_published_index(
        tmp_path
    )

    manager = IndexManager(
        dimension=3,
        storage_dir=tmp_path,
    )

    assert manager.refresh_tenant(tenant_id) is True

    original_index = manager._tenant_indexes[tenant_id]

    second_product = uuid4()

    _add_product(
        publisher,
        tenant_id,
        second_product,
        [0.0, 1.0, 0.0],
    )

    publisher.save_tenant(tenant_id)

    original_loader = manager._load_tenant_snapshot

    def load_with_inconsistent_generation(requested_tenant_id):
        replacement = original_loader(requested_tenant_id)
        replacement.generation = "unexpected-generation"
        return replacement

    monkeypatch.setattr(
        manager,
        "_load_tenant_snapshot",
        load_with_inconsistent_generation,
    )

    with pytest.raises(RuntimeError, match="generation changed during refresh"):
        manager.refresh_tenant(tenant_id)

    assert manager._tenant_indexes[tenant_id] is original_index
    assert manager.get_product_count(tenant_id) == 1
    assert _search_product_ids(manager, tenant_id) == {first_product}
