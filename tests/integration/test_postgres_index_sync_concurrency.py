
import os
from pathlib import Path
from threading import Event, Thread

import pytest

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from bamo.ml.workers.index_sync_worker import IndexSyncWorker


@pytest.fixture
def postgres_sessions():
    """
    Create independent PostgreSQL sessions for concurrency testing.

    Requires BAMO_TEST_DATABASE_URL to point specifically to bamo_test.
    """

    database_url = os.getenv("BAMO_TEST_DATABASE_URL")

    if not database_url:
        pytest.skip(
            "Set BAMO_TEST_DATABASE_URL to run PostgreSQL "
            "concurrency tests."
        )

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
                    "Safety check failed: PostgreSQL concurrency tests "
                    "must run against bamo_test, not another database."
                )

        SessionFactory = sessionmaker(
            bind=engine,
            autoflush=False,
            expire_on_commit=False,
        )

        yield SessionFactory

    finally:
        engine.dispose()


def test_two_workers_serialize_same_tenant_lock(postgres_sessions):
    """
    Verify that two independent PostgreSQL sessions cannot
    simultaneously hold the same tenant advisory lock.
    """

    # We only need the worker's lock implementation.
    worker = IndexSyncWorker.__new__(IndexSyncWorker)

    tenant_id = __import__("uuid").uuid4()

    first_session = postgres_sessions()
    second_worker_started = Event()
    second_worker_acquired = Event()
    release_second_worker = Event()

    worker_errors = []

    def second_worker():
        try:
            with postgres_sessions() as second_session:
                second_worker_started.set()

                worker._acquire_tenant_lock(
                    second_session,
                    tenant_id,
                )

                second_worker_acquired.set()

                # Keep the transaction open until the test releases it.
                release_second_worker.wait(timeout=10)

                second_session.commit()

        except Exception as error:
            worker_errors.append(error)
            second_worker_acquired.set()

    thread = Thread(target=second_worker, daemon=True)

    try:
        # Worker A acquires the tenant lock first.
        worker._acquire_tenant_lock(
            first_session,
            tenant_id,
        )

        thread.start()

        assert second_worker_started.wait(timeout=5), (
            "Second worker did not start."
        )

        # Worker B must wait while Worker A holds the transaction lock.
        assert not second_worker_acquired.wait(timeout=0.5), (
            "Second worker acquired a tenant lock that was "
            "already held by the first worker."
        )

        # Committing Worker A releases its transaction-level lock.
        first_session.commit()

        # Worker B should now acquire the same tenant lock.
        assert second_worker_acquired.wait(timeout=5), (
            "Second worker did not acquire the lock after "
            "the first worker committed."
        )

        assert not worker_errors, (
            f"Second worker encountered an error: {worker_errors}"
        )

    finally:
        # Always release the first lock and allow the second worker
        # to finish, even when an assertion fails.
        first_session.rollback()
        release_second_worker.set()

        if thread.is_alive():
            thread.join(timeout=10)

        first_session.close()

    assert not thread.is_alive(), (
        "Second worker thread did not finish."
    )

    assert not worker_errors, (
        f"Second worker encountered an error: {worker_errors}"
    )
