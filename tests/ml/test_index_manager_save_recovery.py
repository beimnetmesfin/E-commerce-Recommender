
import json
import os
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


def test_save_failure_while_writing_snapshot_cleans_temporary_directory(
    tmp_path,
    monkeypatch,
):
    tenant_id = uuid4()
    product_id = uuid4()

    manager = IndexManager(dimension=3, storage_dir=tmp_path)

    _add_product(
        manager,
        tenant_id,
        product_id,
        [1.0, 0.0, 0.0],
    )

    tenant_dir = tmp_path / str(tenant_id)

    def fail_save(*args, **kwargs):
        raise OSError("Simulated FAISS snapshot write failure")

    monkeypatch.setattr(
        manager._tenant_indexes[tenant_id].store,
        "save",
        fail_save,
    )

    with pytest.raises(
        OSError,
        match="Simulated FAISS snapshot write failure",
    ):
        manager.save_tenant(tenant_id)

    assert tenant_dir.exists()
    assert list(tenant_dir.iterdir()) == []


def test_save_failure_before_manifest_publication_preserves_old_snapshot(
    tmp_path,
    monkeypatch,
):
    tenant_id = uuid4()
    old_product = uuid4()
    new_product = uuid4()

    manager = IndexManager(dimension=3, storage_dir=tmp_path)

    _add_product(
        manager,
        tenant_id,
        old_product,
        [1.0, 0.0, 0.0],
    )

    old_snapshot = manager.save_tenant(tenant_id)

    tenant_dir = tmp_path / str(tenant_id)
    manifest_path = tenant_dir / "manifest.json"

    old_manifest_text = manifest_path.read_text(encoding="utf-8")
    old_manifest = json.loads(old_manifest_text)
    old_generation = old_manifest["generation"]

    _add_product(
        manager,
        tenant_id,
        new_product,
        [0.0, 1.0, 0.0],
    )

    real_replace = os.replace

    def fail_manifest_replace(source, destination):
        if str(destination) == str(manifest_path):
            raise OSError("Simulated manifest publication failure")

        return real_replace(source, destination)

    monkeypatch.setattr(
        "bamo.ml.vector_store.index_manager.os.replace",
        fail_manifest_replace,
    )

    with pytest.raises(
        OSError,
        match="Simulated manifest publication failure",
    ):
        manager.save_tenant(tenant_id)

    # The active manifest must not change.
    assert manifest_path.read_text(encoding="utf-8") == old_manifest_text

    # The previous active generation must remain intact.
    assert old_snapshot.is_dir()
    assert (tenant_dir / old_generation).is_dir()

    # The failed generation and temporary manifest must be cleaned up.
    remaining_entries = {
        path.name
        for path in tenant_dir.iterdir()
    }

    assert remaining_entries == {
        "manifest.json",
        old_generation,
    }

    # A fresh manager must still load the previous valid snapshot.
    recovered_manager = IndexManager(
        dimension=3,
        storage_dir=tmp_path,
    )

    recovered_manager.load_tenant(tenant_id)

    results = recovered_manager.search(
        tenant_id,
        np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32),
        k=5,
    )

    returned_products = {
        product_id
        for product_id, _ in results[0]
    }

    assert old_product in returned_products
    assert new_product not in returned_products
