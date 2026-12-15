import json
import os
import shutil
import subprocess
from uuid import uuid4

import numpy as np
import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from bamo.ml.vector_store.index_manager import IndexManager
from bamo.ml.workers.index_generation_cleanup import (
    cleanup_tenant_generations,
)


@pytest.fixture
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Session = sessionmaker(bind=engine)

    try:
        with Session() as db:
            yield db
    finally:
        engine.dispose()


def _add_product(manager, tenant_id, product_id, embedding):
    manager.add_products(
        tenant_id,
        [product_id],
        np.asarray([embedding], dtype=np.float32),
    )


def _create_two_generations(manager, tenant_id):
    first_product = uuid4()
    second_product = uuid4()

    _add_product(
        manager,
        tenant_id,
        first_product,
        [1.0, 0.0, 0.0],
    )
    first_snapshot = manager.save_tenant(tenant_id)

    _add_product(
        manager,
        tenant_id,
        second_product,
        [0.0, 1.0, 0.0],
    )
    second_snapshot = manager.save_tenant(tenant_id)

    return first_snapshot, second_snapshot


def _create_directory_junction(link: Path, target: Path):
    """Create a Windows directory junction for filesystem security tests."""
    if os.name != "nt":
        pytest.skip("Windows directory junction test.")

    target.mkdir(parents=True, exist_ok=True)

    result = subprocess.run(
        [
            "cmd",
            "/c",
            "mklink",
            "/J",
            str(link),
            str(target),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode != 0:
        pytest.skip(
            "Could not create Windows directory junction: "
            f"{result.stderr or result.stdout}"
        )

    assert link.is_junction()


def test_cleanup_deletes_old_generations_and_preserves_active_snapshot(
    tmp_path,
    db_session,
):
    tenant_id = uuid4()

    manager = IndexManager(
        dimension=3,
        storage_dir=tmp_path,
    )

    old_snapshot, active_snapshot = _create_two_generations(
        manager,
        tenant_id,
    )

    tenant_dir = tmp_path / str(tenant_id)

    temporary_dir = tenant_dir / ".tmp-incomplete"
    temporary_dir.mkdir()

    unknown_dir = tenant_dir / "unrecognized-directory"
    unknown_dir.mkdir()

    deleted = cleanup_tenant_generations(
        db_session,
        manager,
        tenant_id,
    )

    db_session.commit()

    assert deleted == [old_snapshot]
    assert not old_snapshot.exists()
    assert active_snapshot.is_dir()

    # Temporary and unrecognized directories are not cleanup targets.
    assert temporary_dir.is_dir()
    assert unknown_dir.is_dir()

    # A fresh manager must still load the active generation.
    recovered_manager = IndexManager(
        dimension=3,
        storage_dir=tmp_path,
    )

    recovered_manager.load_tenant(tenant_id)

    results = recovered_manager.search(
        tenant_id,
        np.asarray([[0.0, 1.0, 0.0]], dtype=np.float32),
        k=5,
    )

    assert len(results) == 1
    assert len(results[0]) == 2


def test_cleanup_preserves_all_generations_when_manifest_is_malformed(
    tmp_path,
    db_session,
):
    tenant_id = uuid4()

    manager = IndexManager(
        dimension=3,
        storage_dir=tmp_path,
    )

    old_snapshot, active_snapshot = _create_two_generations(
        manager,
        tenant_id,
    )

    manifest_path = (
        tmp_path / str(tenant_id) / "manifest.json"
    )

    manifest_path.write_text(
        "{ invalid JSON",
        encoding="utf-8",
    )

    deleted = cleanup_tenant_generations(
        db_session,
        manager,
        tenant_id,
    )

    db_session.commit()

    assert deleted == []
    assert old_snapshot.is_dir()
    assert active_snapshot.is_dir()


def test_cleanup_preserves_all_generations_when_active_snapshot_is_missing(
    tmp_path,
    db_session,
):
    tenant_id = uuid4()

    manager = IndexManager(
        dimension=3,
        storage_dir=tmp_path,
    )

    old_snapshot, active_snapshot = _create_two_generations(
        manager,
        tenant_id,
    )

    shutil.rmtree(active_snapshot)

    deleted = cleanup_tenant_generations(
        db_session,
        manager,
        tenant_id,
    )

    db_session.commit()

    assert deleted == []
    assert old_snapshot.is_dir()
    assert not active_snapshot.exists()


def test_cleanup_does_nothing_when_manifest_is_missing(
    tmp_path,
    db_session,
):
    tenant_id = uuid4()

    manager = IndexManager(
        dimension=3,
        storage_dir=tmp_path,
    )

    tenant_dir = tmp_path / str(tenant_id)
    tenant_dir.mkdir()

    generation_dir = tenant_dir / uuid4().hex
    generation_dir.mkdir()

    deleted = cleanup_tenant_generations(
        db_session,
        manager,
        tenant_id,
    )

    db_session.commit()

    assert deleted == []
    assert generation_dir.is_dir()


def test_cleanup_rejects_tenant_directory_junction(
    tmp_path,
    db_session,
):
    tenant_id = uuid4()

    storage_dir = tmp_path / "storage"
    outside_tenant = tmp_path / "outside-tenant"

    storage_dir.mkdir()
    outside_tenant.mkdir()

    sentinel = outside_tenant / "tenant-sentinel.txt"
    sentinel.write_text(
        "must remain untouched",
        encoding="utf-8",
    )

    tenant_link = storage_dir / str(tenant_id)
    _create_directory_junction(tenant_link, outside_tenant)

    manager = IndexManager(
        dimension=3,
        storage_dir=storage_dir,
    )

    deleted = cleanup_tenant_generations(
        db_session,
        manager,
        tenant_id,
    )

    db_session.commit()

    assert deleted == []
    assert sentinel.is_file()
    assert sentinel.read_text(encoding="utf-8") == "must remain untouched"


def test_cleanup_rejects_obsolete_generation_junction_without_partial_deletion(
    tmp_path,
    db_session,
):
    tenant_id = uuid4()

    manager = IndexManager(
        dimension=3,
        storage_dir=tmp_path,
    )

    old_snapshot, active_snapshot = _create_two_generations(
        manager,
        tenant_id,
    )

    tenant_dir = tmp_path / str(tenant_id)

    # Replace the original obsolete snapshot with a junction to an
    # external directory.
    shutil.rmtree(old_snapshot)

    outside_generation = tmp_path / "outside-generation"
    external_sentinel = outside_generation / "external-sentinel.txt"
    external_sentinel.parent.mkdir(parents=True)
    external_sentinel.write_text(
        "must never be deleted",
        encoding="utf-8",
    )

    _create_directory_junction(
        old_snapshot,
        outside_generation,
    )

    # Add another normal obsolete generation. Cleanup must not delete it
    # before discovering the unsafe junction.
    normal_old_generation = tenant_dir / uuid4().hex
    normal_old_generation.mkdir()

    normal_sentinel = normal_old_generation / "sentinel.txt"
    normal_sentinel.write_text(
        "must remain because cleanup should abort",
        encoding="utf-8",
    )

    deleted = cleanup_tenant_generations(
        db_session,
        manager,
        tenant_id,
    )

    db_session.commit()

    assert deleted == []

    # The active snapshot remains available.
    assert active_snapshot.is_dir()

    # The redirected generation remains a junction.
    assert old_snapshot.is_junction()

    # The external target and its sentinel remain untouched.
    assert external_sentinel.is_file()
    assert (
        external_sentinel.read_text(encoding="utf-8")
        == "must never be deleted"
    )

    # No normal obsolete generation was partially deleted.
    assert normal_old_generation.is_dir()
    assert normal_sentinel.is_file()
    assert (
        normal_sentinel.read_text(encoding="utf-8")
        == "must remain because cleanup should abort"
    )
