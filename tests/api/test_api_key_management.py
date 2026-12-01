
import pytest

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.database.base import Base
from bamo.database.models.tenant import Tenant
from bamo.database.models.api_key import APIKey
from bamo.authentication.api_keys import create_api_key
from bamo.authentication.management import revoke_api_key


@pytest.fixture
def db_session():
    """Create an isolated in-memory SQLite database."""

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(bind=engine)

    TestingSessionLocal = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    with TestingSessionLocal() as session:
        yield session

    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture
def tenants_and_api_keys(db_session):
    """Create two tenants with independent API keys."""

    tenant_a = Tenant(
        name="Electronics Store",
        slug="electronics-store",
    )

    tenant_b = Tenant(
        name="Fashion Store",
        slug="fashion-store",
    )

    db_session.add_all([tenant_a, tenant_b])
    db_session.flush()

    api_key_a, raw_key_a = create_api_key(
        tenant_id=tenant_a.id,
        name="Electronics API Key",
    )

    api_key_b, raw_key_b = create_api_key(
        tenant_id=tenant_b.id,
        name="Fashion API Key",
    )

    db_session.add_all([api_key_a, api_key_b])
    db_session.commit()

    return (
        tenant_a,
        api_key_a,
        raw_key_a,
        tenant_b,
        api_key_b,
        raw_key_b,
    )


def test_tenant_can_revoke_own_api_key(
    db_session,
    tenants_and_api_keys,
):
    (
        tenant_a,
        api_key_a,
        _,
        _,
        _,
        _,
    ) = tenants_and_api_keys

    result = revoke_api_key(
        db=db_session,
        tenant_id=tenant_a.id,
        api_key_id=api_key_a.id,
    )

    assert result is True

    db_session.refresh(api_key_a)

    assert api_key_a.is_active is False


def test_tenant_cannot_revoke_another_tenants_api_key(
    db_session,
    tenants_and_api_keys,
):
    (
        tenant_a,
        _,
        _,
        _,
        api_key_b,
        _,
    ) = tenants_and_api_keys

    result = revoke_api_key(
        db=db_session,
        tenant_id=tenant_a.id,
        api_key_id=api_key_b.id,
    )

    assert result is False

    db_session.refresh(api_key_b)

    assert api_key_b.is_active is True


def test_revoke_nonexistent_api_key_returns_false(
    db_session,
    tenants_and_api_keys,
):
    from uuid import uuid4

    tenant_a, _, _, _, _, _ = tenants_and_api_keys

    result = revoke_api_key(
        db=db_session,
        tenant_id=tenant_a.id,
        api_key_id=uuid4(),
    )

    assert result is False


def test_revoking_already_revoked_key_returns_false(
    db_session,
    tenants_and_api_keys,
):
    tenant_a, api_key_a, _, _, _, _ = tenants_and_api_keys

    first_result = revoke_api_key(
        db=db_session,
        tenant_id=tenant_a.id,
        api_key_id=api_key_a.id,
    )

    second_result = revoke_api_key(
        db=db_session,
        tenant_id=tenant_a.id,
        api_key_id=api_key_a.id,
    )

    assert first_result is True
    assert second_result is False
