import json
import os
from uuid import uuid4

import numpy as np
import pytest

from bamo.ml.vector_store.index_manager import IndexManager
from bamo.ml.vector_store.storage_paths import (
    TenantStoragePaths,
    UnsafeStoragePathError,
)


def _create_saved_index(tmp_path, product_count=1):
    tenant_id = uuid4()
    product_ids = [uuid4() for _ in range(product_count)]

    manager = IndexManager(
        dimension=3,
        storage_dir=tmp_path,
    )

    embeddings = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ][:product_count],
        dtype=np.float32,
    )

    manager.add_products(
        tenant_id,
        product_ids,
        embeddings,
    )

    snapshot_dir = manager.save_tenant(tenant_id)

    return tenant_id, product_ids, snapshot_dir


def _read_mapping(snapshot_dir):
    mapping_path = snapshot_dir / "mapping.json"
    return mapping_path, json.loads(
        mapping_path.read_text(encoding="utf-8")
    )


def _write_mapping(mapping_path, mapping):
    mapping_path.write_text(
        json.dumps(mapping, indent=2),
        encoding="utf-8",
    )


def test_failed_first_save_cleans_orphaned_snapshot(
    tmp_path,
    monkeypatch,
):
    tenant_id = uuid4()
    product_id = uuid4()

    manager = IndexManager(
        dimension=3,
        storage_dir=tmp_path,
    )

    manager.add_products(
        tenant_id,
        [product_id],
        np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32),
    )

    tenant_dir = tmp_path / str(tenant_id)
    manifest_path = tenant_dir / "manifest.json"

    real_replace = os.replace

    def fail_manifest_replace(source, destination):
        if str(destination) == str(manifest_path):
            raise OSError("Simulated first manifest publication failure")

        return real_replace(source, destination)

    monkeypatch.setattr(
        "bamo.ml.vector_store.index_manager.os.replace",
        fail_manifest_replace,
    )

    with pytest.raises(
        OSError,
        match="first manifest publication failure",
    ):
        manager.save_tenant(tenant_id)

    assert tenant_dir.exists()
    assert list(tenant_dir.iterdir()) == []


def test_failed_save_cleans_temporary_directory_when_manifest_path_is_invalid(
    tmp_path,
):
    tenant_id = uuid4()
    manager = IndexManager(
        dimension=3,
        storage_dir=tmp_path,
    )

    manager.add_products(
        tenant_id,
        [uuid4()],
        np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32),
    )

    tenant_dir = tmp_path / str(tenant_id)
    tenant_dir.mkdir()

    # A directory cannot be used as the manifest file.
    # This makes manifest path validation fail after the temporary
    # generation directory has been created.
    manifest_path = tenant_dir / "manifest.json"
    manifest_path.mkdir()

    with pytest.raises(UnsafeStoragePathError):
        manager.save_tenant(tenant_id)

    # The invalid manifest directory remains untouched, but the
    # failed save must not leave a temporary generation directory.
    assert list(tenant_dir.iterdir()) == [manifest_path]


def test_load_missing_tenant_does_not_create_tenant_directory(
    tmp_path,
):
    tenant_id = uuid4()

    manager = IndexManager(
        dimension=3,
        storage_dir=tmp_path,
    )

    tenant_dir = tmp_path / str(tenant_id)

    with pytest.raises(FileNotFoundError):
        manager.load_tenant(tenant_id)

    assert not tenant_dir.exists()


def test_generation_directory_does_not_create_missing_tenant_when_create_false(
    tmp_path,
):
    tenant_id = uuid4()
    generation = uuid4().hex

    storage_paths = TenantStoragePaths(tmp_path)

    result = storage_paths.generation_directory(
        tenant_id,
        generation,
        create=False,
    )

    assert result == tmp_path / str(tenant_id) / generation
    assert not result.exists()
    assert not (tmp_path / str(tenant_id)).exists()


def test_generation_directory_does_not_create_missing_storage_root(
    tmp_path,
):
    storage_dir = tmp_path / "missing-storage"
    tenant_id = uuid4()

    storage_paths = TenantStoragePaths(storage_dir)

    with pytest.raises(FileNotFoundError):
        storage_paths.generation_directory(
            tenant_id,
            uuid4().hex,
            create=False,
        )

    assert not storage_dir.exists()


@pytest.mark.parametrize(
    "manifest_data",
    [
        {"tenant_id": str(uuid4()), "generation": "valid-generation"},
        {"tenant_id": "PLACEHOLDER"},
        None,
    ],
    ids=[
        "wrong-tenant",
        "missing-generation",
        "invalid-json",
    ],
)
def test_load_rejects_invalid_manifest_metadata(
    tmp_path,
    manifest_data,
):
    tenant_id, _, _ = _create_saved_index(tmp_path)

    manifest_path = tmp_path / str(tenant_id) / "manifest.json"

    if manifest_data is None:
        manifest_path.write_text(
            "{invalid json",
            encoding="utf-8",
        )
    else:
        if manifest_data.get("tenant_id") == "PLACEHOLDER":
            manifest_data = {"tenant_id": str(tenant_id)}

        manifest_path.write_text(
            json.dumps(manifest_data),
            encoding="utf-8",
        )

    manager = IndexManager(
        dimension=3,
        storage_dir=tmp_path,
    )

    with pytest.raises(ValueError):
        manager.load_tenant(tenant_id)


def test_load_rejects_mapping_for_another_tenant(tmp_path):
    tenant_id, _, snapshot_dir = _create_saved_index(tmp_path)

    mapping_path, mapping = _read_mapping(snapshot_dir)
    mapping["tenant_id"] = str(uuid4())
    _write_mapping(mapping_path, mapping)

    manager = IndexManager(dimension=3, storage_dir=tmp_path)

    with pytest.raises(ValueError, match="Tenant ID"):
        manager.load_tenant(tenant_id)


def test_load_rejects_wrong_saved_dimension(tmp_path):
    tenant_id, _, snapshot_dir = _create_saved_index(tmp_path)

    mapping_path, mapping = _read_mapping(snapshot_dir)
    mapping["dimension"] = 128
    _write_mapping(mapping_path, mapping)

    manager = IndexManager(dimension=3, storage_dir=tmp_path)

    with pytest.raises(ValueError, match="dimension"):
        manager.load_tenant(tenant_id)


@pytest.mark.parametrize(
    "invalid_vector_id",
    [-1, True, 1.5, "0"],
    ids=["negative", "boolean", "float", "string"],
)
def test_load_rejects_invalid_saved_vector_ids(
    tmp_path,
    invalid_vector_id,
):
    tenant_id, _, snapshot_dir = _create_saved_index(tmp_path)

    mapping_path, mapping = _read_mapping(snapshot_dir)
    mapping["products"][0]["vector_id"] = invalid_vector_id
    _write_mapping(mapping_path, mapping)

    manager = IndexManager(dimension=3, storage_dir=tmp_path)

    with pytest.raises(ValueError, match="vector ID"):
        manager.load_tenant(tenant_id)


def test_load_rejects_duplicate_saved_vector_ids(tmp_path):
    tenant_id, _, snapshot_dir = _create_saved_index(
        tmp_path,
        product_count=2,
    )

    mapping_path, mapping = _read_mapping(snapshot_dir)
    mapping["products"][1]["vector_id"] = (
        mapping["products"][0]["vector_id"]
    )
    _write_mapping(mapping_path, mapping)

    manager = IndexManager(dimension=3, storage_dir=tmp_path)

    with pytest.raises(ValueError, match="Duplicate saved vector ID"):
        manager.load_tenant(tenant_id)


@pytest.mark.parametrize(
    "invalid_next_id",
    [0, True, 1.5, "2"],
    ids=["zero", "boolean", "float", "string"],
)
def test_load_rejects_invalid_next_vector_id(
    tmp_path,
    invalid_next_id,
):
    tenant_id, _, snapshot_dir = _create_saved_index(tmp_path)

    mapping_path, mapping = _read_mapping(snapshot_dir)
    mapping["next_vector_id"] = invalid_next_id
    _write_mapping(mapping_path, mapping)

    manager = IndexManager(dimension=3, storage_dir=tmp_path)

    with pytest.raises(ValueError, match="next vector ID"):
        manager.load_tenant(tenant_id)


def test_load_rejects_next_vector_id_not_greater_than_existing_ids(
    tmp_path,
):
    tenant_id, _, snapshot_dir = _create_saved_index(
        tmp_path,
        product_count=2,
    )

    mapping_path, mapping = _read_mapping(snapshot_dir)
    mapping["next_vector_id"] = 1
    _write_mapping(mapping_path, mapping)

    manager = IndexManager(dimension=3, storage_dir=tmp_path)

    with pytest.raises(ValueError, match="next vector ID sequence"):
        manager.load_tenant(tenant_id)


def test_load_rejects_faiss_mapping_count_mismatch(tmp_path):
    tenant_id, _, snapshot_dir = _create_saved_index(
        tmp_path,
        product_count=2,
    )

    mapping_path, mapping = _read_mapping(snapshot_dir)
    mapping["products"].pop()
    _write_mapping(mapping_path, mapping)

    manager = IndexManager(dimension=3, storage_dir=tmp_path)

    with pytest.raises(ValueError, match="counts differ"):
        manager.load_tenant(tenant_id)
