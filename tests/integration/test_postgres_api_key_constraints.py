import os
from uuid import uuid4

import pytest

from sqlalchemy import create_engine, func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from bamo.database.models import APIKey, Tenant


@pytest.fixture
def postgres_sessions():
    """Create independent sessions against the dedicated test database."""

    database_url = os.getenv("BAMO_TEST_DATABASE_URL")

    if not database_url:
        pytest.skip(
            "Set BAMO_TEST_DATABASE_URL to run PostgreSQL "
            "constraint tests."
        )

    engine = create_engine(
        database_url,
        pool_pre_ping=True,
    )

    try:
        with engine.connect() as connection:
            database_name = connection.execute(
                text("SELECT current_database()")
            ).scalar_one()

            if database_name != "bamo_test":
                pytest.fail(
                    "Safety check failed: API-key constraint tests "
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


@pytest.fixture
def test_tenant_id(postgres_sessions):
    """Create an isolated tenant and remove it after the test."""

    tenant_id = uuid4()

    with postgres_sessions() as db:
        db.add(
            Tenant(
                id=tenant_id,
                name="API Key Constraint Test",
                slug=f"api-key-constraints-{tenant_id.hex}",
            )
        )
        db.commit()

    yield tenant_id

    with postgres_sessions() as db:
        db.execute(
            text("DELETE FROM tenants WHERE id = :tenant_id"),
            {"tenant_id": tenant_id},
        )
        db.commit()


def make_api_key(tenant_id, key_hash):
    """Build an API key with explicit test values."""

    return APIKey(
        tenant_id=tenant_id,
        name="Constraint Test Key",
        key_prefix="bamo_live_test",
        key_hash=key_hash,
    )


def test_duplicate_api_key_hash_is_rejected(
    postgres_sessions,
    test_tenant_id,
):
    """PostgreSQL must enforce unique API-key hashes."""

    key_hash = "a" * 64

    with postgres_sessions() as db:
        db.add(make_api_key(test_tenant_id, key_hash))
        db.commit()

        db.add(make_api_key(test_tenant_id, key_hash))

        with pytest.raises(IntegrityError):
            db.commit()

        db.rollback()

        stored_count = db.scalar(
            select(func.count())
            .select_from(APIKey)
            .where(APIKey.key_hash == key_hash)
        )

        assert stored_count == 1


def test_api_key_with_nonexistent_tenant_is_rejected(
    postgres_sessions,
):
    """PostgreSQL must enforce the API-key tenant foreign key."""

    nonexistent_tenant_id = uuid4()

    with postgres_sessions() as db:
        db.add(
            make_api_key(
                nonexistent_tenant_id,
                "b" * 64,
            )
        )

        with pytest.raises(IntegrityError):
            db.commit()

        db.rollback()

        stored_count = db.scalar(
            select(func.count())
            .select_from(APIKey)
            .where(
                APIKey.tenant_id == nonexistent_tenant_id
            )
        )

        assert stored_count == 0


def test_api_key_without_tenant_id_is_rejected(
    postgres_sessions,
):
    """PostgreSQL must enforce the non-null tenant_id column."""

    with postgres_sessions() as db:
        db.add(
            make_api_key(
                None,
                "c" * 64,
            )
        )

        with pytest.raises(IntegrityError):
            db.commit()

        db.rollback()

        stored_count = db.scalar(
            select(func.count())
            .select_from(APIKey)
            .where(APIKey.key_hash == "c" * 64)
        )

        assert stored_count == 0


def test_deleting_tenant_cascades_to_api_keys(
    postgres_sessions,
    test_tenant_id,
):
    """The database must cascade tenant deletion to its API keys."""

    key_hash = "d" * 64

    with postgres_sessions() as db:
        db.add(make_api_key(test_tenant_id, key_hash))
        db.commit()

        stored_key = db.scalar(
            select(APIKey).where(
                APIKey.key_hash == key_hash
            )
        )

        assert stored_key is not None

    # Use direct SQL so the test verifies PostgreSQL's foreign-key
    # ON DELETE CASCADE behavior, independently of ORM relationships.
    with postgres_sessions() as db:
        db.execute(
            text("DELETE FROM tenants WHERE id = :tenant_id"),
            {"tenant_id": test_tenant_id},
        )
        db.commit()

    with postgres_sessions() as db:
        remaining_key = db.scalar(
            select(APIKey).where(
                APIKey.key_hash == key_hash
            )
        )

        assert remaining_key is None
