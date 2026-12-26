
import os
from datetime import datetime, timedelta, timezone
from threading import Event, Thread
from uuid import uuid4

import pytest

from sqlalchemy import create_engine, delete, text, update
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import sessionmaker

from bamo.database.models import IndexSyncJob, Tenant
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


@pytest.fixture
def reclaimed_job(postgres_sessions):
    """
    Create a job, claim it, expire its lease, and reclaim it.

    Returns the original and replacement claim tokens so tests can
    verify that the stale worker cannot modify the replacement claim.
    """

    tenant_id = uuid4()
    product_id = uuid4()
    worker = IndexSyncWorker.__new__(IndexSyncWorker)

    try:
        with postgres_sessions() as db:
            db.add(
                Tenant(
                    id=tenant_id,
                    name="Stale Claim Test Company",
                    slug=f"stale-claim-test-{tenant_id.hex}",
                )
            )
            db.commit()

        with postgres_sessions() as db:
            job = IndexSyncJob(
                tenant_id=tenant_id,
                product_id=product_id,
                status="pending",
                attempts=0,
                available_at=datetime.now(timezone.utc)
                - timedelta(seconds=1),
            )
            db.add(job)
            db.commit()
            job_id = job.id

        # Worker A obtains the first claim.
        with postgres_sessions() as db:
            first_claim = worker._claim_next_job(db)

        assert first_claim is not None
        assert first_claim[0] == job_id
        old_claim_token = first_claim[1]

        # Simulate an expired lease so another worker can reclaim it.
        expired_time = (
            datetime.now(timezone.utc)
            - worker.LEASE_TIMEOUT
            - timedelta(seconds=1)
        )

        with postgres_sessions() as db:
            db.execute(
                update(IndexSyncJob)
                .where(IndexSyncJob.id == job_id)
                .values(locked_at=expired_time)
            )
            db.commit()

        # Worker B obtains a new claim and a different ownership token.
        with postgres_sessions() as db:
            second_claim = worker._claim_next_job(db)

        assert second_claim is not None
        assert second_claim[0] == job_id
        new_claim_token = second_claim[1]

        assert new_claim_token != old_claim_token

        yield {
            "worker": worker,
            "tenant_id": tenant_id,
            "job_id": job_id,
            "old_claim_token": old_claim_token,
            "new_claim_token": new_claim_token,
        }

    finally:
        # Tenant deletion cascades to its synchronization jobs.
        with postgres_sessions() as db:
            db.execute(
                delete(Tenant).where(Tenant.id == tenant_id)
            )
            db.commit()


def test_two_workers_serialize_same_tenant_lock(postgres_sessions):
    """
    Verify that two independent PostgreSQL sessions cannot
    simultaneously hold the same tenant advisory lock.
    """

    worker = IndexSyncWorker.__new__(IndexSyncWorker)

    tenant_id = uuid4()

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
                release_second_worker.wait(timeout=10)
                second_session.commit()

        except Exception as error:
            worker_errors.append(error)
            second_worker_acquired.set()

    thread = Thread(target=second_worker, daemon=True)

    try:
        worker._acquire_tenant_lock(first_session, tenant_id)

        thread.start()

        assert second_worker_started.wait(timeout=5), (
            "Second worker did not start."
        )

        assert not second_worker_acquired.wait(timeout=0.5), (
            "Second worker acquired a tenant lock that was "
            "already held by the first worker."
        )

        first_session.commit()

        assert second_worker_acquired.wait(timeout=5), (
            "Second worker did not acquire the lock after "
            "the first worker committed."
        )

        assert not worker_errors, (
            f"Second worker encountered an error: {worker_errors}"
        )

    finally:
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


def test_different_tenants_do_not_block_each_other(postgres_sessions):
    """
    Verify that holding one tenant's advisory lock does not
    prevent another tenant from acquiring its own lock.
    """

    worker = IndexSyncWorker.__new__(IndexSyncWorker)

    tenant_a_id = uuid4()
    tenant_b_id = uuid4()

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
                    tenant_b_id,
                )

                second_worker_acquired.set()
                release_second_worker.wait(timeout=10)
                second_session.commit()

        except Exception as error:
            worker_errors.append(error)
            second_worker_acquired.set()

    thread = Thread(target=second_worker, daemon=True)

    try:
        worker._acquire_tenant_lock(first_session, tenant_a_id)

        thread.start()

        assert second_worker_started.wait(timeout=5), (
            "Second worker did not start."
        )

        assert second_worker_acquired.wait(timeout=5), (
            "Tenant B was blocked by Tenant A's advisory lock."
        )

        assert not worker_errors, (
            f"Second worker encountered an error: {worker_errors}"
        )

    finally:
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


def test_advisory_lock_wait_respects_configured_timeout(
    postgres_sessions,
    monkeypatch,
):
    """
    Verify that a blocked advisory-lock request fails after the
    configured PostgreSQL lock timeout instead of waiting forever.

    This test must run only against bamo_test.
    """

    monkeypatch.setenv(
        "BAMO_INDEX_TENANT_LOCK_TIMEOUT_SECONDS",
        "1",
    )

    worker = IndexSyncWorker.__new__(IndexSyncWorker)
    tenant_id = uuid4()

    first_session = postgres_sessions()
    second_session = postgres_sessions()

    try:
        # Session A acquires and holds the tenant advisory lock.
        worker._acquire_tenant_lock(
            first_session,
            tenant_id,
        )

        # Session B must fail to acquire the same lock after 1 second.
        with pytest.raises(DBAPIError) as exc_info:
            worker._acquire_tenant_lock(
                second_session,
                tenant_id,
            )

        # PostgreSQL SQLSTATE 55P03 means lock_not_available.
        assert getattr(
            exc_info.value.orig,
            "sqlstate",
            None,
        ) == "55P03"

        # PostgreSQL aborts B's transaction after the lock timeout.
        # Rollback restores the session and releases transaction state.
        second_session.rollback()

        # Session A can release the lock normally.
        first_session.commit()

    finally:
        second_session.rollback()
        first_session.rollback()

        second_session.close()
        first_session.close()


def test_stale_worker_cannot_complete_reclaimed_job(
    postgres_sessions,
    reclaimed_job,
):
    """
    Verify that an old claim token cannot complete a job
    after another worker has reclaimed it.
    """

    worker = reclaimed_job["worker"]
    job_id = reclaimed_job["job_id"]
    old_token = reclaimed_job["old_claim_token"]
    new_token = reclaimed_job["new_claim_token"]

    with postgres_sessions() as db:
        completed = worker._mark_completed(
            db,
            job_id,
            old_token,
        )

        assert completed is False

    with postgres_sessions() as db:
        job = db.get(IndexSyncJob, job_id)

        assert job.status == "processing"
        assert job.claim_token == new_token
        assert job.attempts == 2
        assert job.locked_at is not None
        assert job.processed_at is None


def test_stale_worker_cannot_record_failure_for_reclaimed_job(
    postgres_sessions,
    reclaimed_job,
):
    """
    Verify that an old claim token cannot change the failure state
    of a job that another worker has reclaimed.
    """

    worker = reclaimed_job["worker"]
    job_id = reclaimed_job["job_id"]
    old_token = reclaimed_job["old_claim_token"]
    new_token = reclaimed_job["new_claim_token"]

    with postgres_sessions() as db:
        recorded = worker._record_failure(
            db,
            job_id,
            old_token,
            RuntimeError("Simulated stale worker failure."),
        )

        assert recorded is False

    with postgres_sessions() as db:
        job = db.get(IndexSyncJob, job_id)

        assert job.status == "processing"
        assert job.claim_token == new_token
        assert job.attempts == 2
        assert job.locked_at is not None
        assert job.last_error is None
        assert job.processed_at is None
