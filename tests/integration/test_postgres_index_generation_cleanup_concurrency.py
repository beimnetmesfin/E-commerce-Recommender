
import os
from threading import Event, Thread
from uuid import uuid4

import numpy as np
import pytest

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from bamo.ml.vector_store.index_manager import IndexManager
from bamo.ml.workers.index_generation_cleanup import (
    cleanup_tenant_generations,
)
from bamo.ml.workers.tenant_lock import acquire_tenant_lock


@pytest.fixture
def postgres_sessions():
    """Use only the dedicated PostgreSQL integration-test database."""

    database_url = os.getenv("BAMO_TEST_DATABASE_URL")

    if not database_url:
        pytest.skip("BAMO_TEST_DATABASE_URL is not configured.")

    engine = create_engine(
        database_url,
        pool_size=3,
        max_overflow=0,
        pool_pre_ping=True,
    )

    try:
        with engine.connect() as connection:
            database_name = connection.execute(
                text("SELECT current_database()")
            ).scalar_one()

        if database_name != "bamo_test":
            pytest.fail(
                "Generation cleanup concurrency tests must run "
                "against the dedicated bamo_test database."
            )

        SessionFactory = sessionmaker(
            bind=engine,
            autoflush=False,
            expire_on_commit=False,
        )

        yield SessionFactory

    finally:
        engine.dispose()


def test_cleanup_waits_for_tenant_rebuild_lock(postgres_sessions, tmp_path):
    """
    Cleanup must wait while another transaction owns the tenant lock.

    After the lock is released, cleanup must preserve the active
    generation and remove the older generation.
    """

    tenant_id = uuid4()

    manager = IndexManager(
        dimension=3,
        storage_dir=tmp_path,
    )

    first_product_id = uuid4()
    second_product_id = uuid4()

    manager.add_products(
        tenant_id,
        [first_product_id],
        np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32),
    )

    old_snapshot = manager.save_tenant(tenant_id)

    manager.add_products(
        tenant_id,
        [second_product_id],
        np.asarray([[0.0, 1.0, 0.0]], dtype=np.float32),
    )

    active_snapshot = manager.save_tenant(tenant_id)

    tenant_dir = tmp_path / str(tenant_id)

    # Cleanup must not remove temporary or unrecognized directories.
    temporary_dir = tenant_dir / ".tmp-preserve"
    temporary_dir.mkdir()

    unknown_dir = tenant_dir / "unrecognized-directory"
    unknown_dir.mkdir()

    first_session = postgres_sessions()

    cleanup_started = Event()
    cleanup_finished = Event()

    cleanup_results = []
    cleanup_errors = []

    def run_cleanup():
        cleanup_started.set()

        try:
            with postgres_sessions() as db:
                deleted = cleanup_tenant_generations(
                    db,
                    manager,
                    tenant_id,
                )

                cleanup_results.extend(deleted)
                db.commit()

        except Exception as error:
            cleanup_errors.append(error)

        finally:
            cleanup_finished.set()

    cleanup_thread = None

    try:
        # Simulate a rebuild holding the tenant advisory lock.
        acquire_tenant_lock(first_session, tenant_id)

        cleanup_thread = Thread(
            target=run_cleanup,
            daemon=True,
        )

        cleanup_thread.start()

        assert cleanup_started.wait(timeout=5), (
            "Cleanup thread did not start."
        )

        # Cleanup must remain blocked while the rebuild owns the lock.
        assert not cleanup_finished.wait(timeout=0.5), (
            "Cleanup proceeded while another transaction held "
            "the tenant advisory lock."
        )

        # Releasing the rebuild transaction allows cleanup to proceed.
        first_session.commit()

        assert cleanup_finished.wait(timeout=10), (
            "Cleanup did not finish after the tenant lock was released."
        )

    finally:
        # Always release the lock if an assertion fails.
        first_session.rollback()
        first_session.close()

        if cleanup_thread is not None:
            cleanup_thread.join(timeout=10)

    assert cleanup_thread is not None
    assert not cleanup_thread.is_alive(), (
        "Cleanup thread did not finish."
    )

    assert not cleanup_errors, (
        f"Cleanup encountered errors: {cleanup_errors}"
    )

    # Only the obsolete generation should have been deleted.
    assert cleanup_results == [old_snapshot]

    assert not old_snapshot.exists()
    assert active_snapshot.is_dir()

    # The active manifest must still point to the valid snapshot.
    verification_manager = IndexManager(
        dimension=3,
        storage_dir=tmp_path,
    )

    verification_manager.load_tenant(tenant_id)

    results = verification_manager.search(
        tenant_id,
        np.asarray([[1.0, 1.0, 0.0]], dtype=np.float32),
        k=10,
    )

    indexed_products = {
        product_id
        for product_id, _ in results[0]
    }

    assert indexed_products == {
        first_product_id,
        second_product_id,
    }

    # Temporary and unrecognized directories must remain untouched.
    assert temporary_dir.is_dir()
    assert unknown_dir.is_dir()
