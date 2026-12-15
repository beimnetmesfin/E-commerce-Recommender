
import os
from threading import Event, Thread
from uuid import uuid4

import pytest

from sqlalchemy import create_engine, func, select, text
from sqlalchemy.orm import sessionmaker

import bamo.authentication.management as management
from bamo.authentication.api_keys import create_api_key
from bamo.database.models import APIKey, Tenant


@pytest.fixture
def postgres_sessions():
    """Create independent sessions against the dedicated test database."""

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
                    "Safety check failed: API-key concurrency tests "
                    "must run against bamo_test."
                )

        session_factory = sessionmaker(
            bind=engine,
            autoflush=False,
            expire_on_commit=False,
        )

        yield session_factory

    finally:
        engine.dispose()


def test_concurrent_rotations_only_allow_one_success(
    postgres_sessions,
    monkeypatch,
):
    """Only one concurrent rotation of the same key may succeed."""

    tenant_id = uuid4()
    target_key_id = None

    first_rotation_entered_key_creation = Event()
    release_first_rotation = Event()
    second_rotation_started = Event()
    second_rotation_finished = Event()

    original_create_api_key = management.create_api_key

    rotation_results = []
    worker_errors = []

    with postgres_sessions() as db:
        tenant = Tenant(
            id=tenant_id,
            name="Concurrent Rotation Test",
            slug=f"concurrent-rotation-{tenant_id.hex}",
        )

        db.add(tenant)
        db.flush()

        target_key, _ = create_api_key(
            tenant_id=tenant_id,
            name="Concurrent Rotation Target",
        )

        db.add(target_key)
        db.commit()

        target_key_id = target_key.id

    def blocking_create_api_key(*args, **kwargs):
        """Pause the first rotation while it holds the row lock."""

        first_rotation_entered_key_creation.set()

        if not release_first_rotation.wait(timeout=15):
            raise TimeoutError(
                "Test did not release the first rotation."
            )

        return original_create_api_key(*args, **kwargs)

    monkeypatch.setattr(
        management,
        "create_api_key",
        blocking_create_api_key,
    )

    def perform_rotation(is_second=False):
        try:
            with postgres_sessions() as db:
                if is_second:
                    second_rotation_started.set()

                result = management.rotate_api_key(
                    db=db,
                    tenant_id=tenant_id,
                    api_key_id=target_key_id,
                )

                rotation_results.append(result)

        except Exception as error:
            worker_errors.append(error)

        finally:
            if is_second:
                second_rotation_finished.set()

    first_thread = Thread(
        target=perform_rotation,
        daemon=True,
    )

    second_thread = Thread(
        target=perform_rotation,
        kwargs={"is_second": True},
        daemon=True,
    )

    try:
        first_thread.start()

        assert first_rotation_entered_key_creation.wait(timeout=10), (
            "First rotation did not reach key creation."
        )

        second_thread.start()

        assert second_rotation_started.wait(timeout=10), (
            "Second rotation did not start."
        )

        # The first transaction still holds the row lock.
        assert not second_rotation_finished.wait(timeout=0.5), (
            "Second rotation completed while the first transaction "
            "was holding the row lock."
        )

    finally:
        release_first_rotation.set()

        first_thread.join(timeout=15)
        second_thread.join(timeout=15)

    assert not first_thread.is_alive(), (
        "First rotation thread did not finish."
    )

    assert not second_thread.is_alive(), (
        "Second rotation thread did not finish."
    )

    assert not worker_errors, (
        f"Rotation worker errors: {worker_errors}"
    )

    successful_rotations = [
        result for result in rotation_results
        if result is not None
    ]

    rejected_rotations = [
        result for result in rotation_results
        if result is None
    ]

    assert len(successful_rotations) == 1
    assert len(rejected_rotations) == 1

    with postgres_sessions() as db:
        old_key = db.get(APIKey, target_key_id)

        assert old_key is not None
        assert old_key.is_active is False

        active_key_count = db.scalar(
            select(func.count())
            .select_from(APIKey)
            .where(
                APIKey.tenant_id == tenant_id,
                APIKey.is_active.is_(True),
            )
        )

        assert active_key_count == 1

    # Remove the test tenant and its API keys.
    with postgres_sessions() as db:
        test_tenant = db.get(Tenant, tenant_id)

        if test_tenant is not None:
            db.delete(test_tenant)
            db.commit()
