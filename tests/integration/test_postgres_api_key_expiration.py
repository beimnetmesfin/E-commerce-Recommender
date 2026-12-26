import os
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from sqlalchemy import select, text, create_engine
from sqlalchemy.orm import sessionmaker

from bamo.authentication.api_keys import create_api_key
from bamo.authentication.service import (
    AuthenticationError,
    authenticate_api_key,
)
from bamo.database.models import APIKey, Tenant


@pytest.fixture
def postgres_sessions():
    """Create independent sessions against the dedicated test database."""

    database_url = os.getenv("BAMO_TEST_DATABASE_URL")

    if not database_url:
        pytest.skip(
            "Set BAMO_TEST_DATABASE_URL to run PostgreSQL "
            "API-key expiration tests."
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
                    "Safety check failed: API-key expiration tests "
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
                name="API Key Expiration Test",
                slug=f"api-key-expiration-{tenant_id.hex}",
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


def test_future_api_key_expiration_works_with_postgres_timezone(
    postgres_sessions,
    test_tenant_id,
):
    """A future timezone-aware expiration must allow authentication."""

    expires_at = datetime.now(timezone.utc) + timedelta(days=1)

    with postgres_sessions() as db:
        api_key, raw_key = create_api_key(
            tenant_id=test_tenant_id,
            name="Future Expiration Test",
        )
        # Simulate an expired key already stored in the database.
        api_key.expires_at = expires_at

        db.add(api_key)
        db.commit()

        api_key_id = api_key.id

    with postgres_sessions() as db:
        authenticated_tenant = authenticate_api_key(
            db=db,
            raw_api_key=raw_key,
        )

        assert authenticated_tenant.id == test_tenant_id

        db.commit()

    with postgres_sessions() as db:
        stored_key = db.scalar(
            select(APIKey).where(APIKey.id == api_key_id)
        )

        assert stored_key is not None
        assert stored_key.expires_at is not None
        assert stored_key.expires_at.tzinfo is not None

        assert (
            stored_key.expires_at.astimezone(timezone.utc)
            == expires_at
        )

        assert stored_key.last_used_at is not None
        assert stored_key.last_used_at.tzinfo is not None

        assert (
            stored_key.last_used_at.astimezone(timezone.utc)
            <= datetime.now(timezone.utc)
        )


def test_expired_api_key_is_rejected_with_postgres_timezone(
    postgres_sessions,
    test_tenant_id,
):
    """A past timezone-aware expiration must reject authentication."""

    expires_at = datetime.now(timezone.utc) - timedelta(days=1)

    with postgres_sessions() as db:
        api_key, raw_key = create_api_key(
            tenant_id=test_tenant_id,
            name="Expired Key Test",
        )

        # Simulate an expired key that already exists in the database.
        api_key.expires_at = expires_at

        db.add(api_key)
        db.commit()

        api_key_id = api_key.id

    with postgres_sessions() as db:
        with pytest.raises(AuthenticationError):
            authenticate_api_key(
                db=db,
                raw_api_key=raw_key,
            )

    with postgres_sessions() as db:
        stored_key = db.scalar(
            select(APIKey).where(APIKey.id == api_key_id)
        )

        assert stored_key is not None
        assert stored_key.expires_at is not None
        assert stored_key.expires_at.tzinfo is not None

        assert (
            stored_key.expires_at.astimezone(timezone.utc)
            == expires_at
        )

        assert stored_key.last_used_at is None
