
import json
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

    import shutil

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
