
import pytest

from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.database.base import Base
from bamo.database.models import APIKey, Tenant
from bamo.authentication.service import (
    authenticate_api_key,
    AuthenticationError,
)
from bamo.core.security import hash_api_key
from bamo.tenants.service import (
    provision_tenant,
    TenantAlreadyExistsError,
)


@pytest.fixture
def db_session():
    """Create an isolated in-memory database for integration tests."""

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


def test_provision_tenant_successfully(db_session):
    tenant, raw_api_key = provision_tenant(
        db=db_session,
        name="Electronics Store",
        slug="electronics-store",
    )

    assert tenant.id is not None
    assert tenant.name == "Electronics Store"
    assert tenant.slug == "electronics-store"
    assert tenant.is_active is True

    assert raw_api_key.startswith("bamo_live_")

    api_key = db_session.scalar(
        select(APIKey).where(
            APIKey.tenant_id == tenant.id
        )
    )

    assert api_key is not None
    assert api_key.is_active is True
    assert api_key.key_hash == hash_api_key(raw_api_key)
    assert raw_api_key not in api_key.key_hash


def test_provisioned_api_key_authenticates_tenant(db_session):
    tenant, raw_api_key = provision_tenant(
        db=db_session,
        name="Fashion Store",
        slug="fashion-store",
    )

    authenticated_tenant = authenticate_api_key(
        db=db_session,
        raw_api_key=raw_api_key,
    )

    assert authenticated_tenant.id == tenant.id
    assert authenticated_tenant.slug == "fashion-store"


def test_duplicate_tenant_slug_is_rejected(db_session):
    provision_tenant(
        db=db_session,
        name="First Store",
        slug="duplicate-store",
    )

    with pytest.raises(TenantAlreadyExistsError):
        provision_tenant(
            db=db_session,
            name="Second Store",
            slug="duplicate-store",
        )

    tenant_count = db_session.scalar(
        select(func.count()).select_from(Tenant)
    )

    assert tenant_count == 1


def test_tenant_creation_rolls_back_if_api_key_creation_fails(
    db_session,
    monkeypatch,
):
    def fail_to_add_api_key(db, api_key):
        raise RuntimeError("Simulated API key database failure.")

    monkeypatch.setattr(
        "bamo.tenants.service.add_api_key",
        fail_to_add_api_key,
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated API key database failure.",
    ):
        provision_tenant(
            db=db_session,
            name="Rollback Store",
            slug="rollback-store",
        )

    tenant_count = db_session.scalar(
        select(func.count()).select_from(Tenant)
    )

    api_key_count = db_session.scalar(
        select(func.count()).select_from(APIKey)
    )

    assert tenant_count == 0
    assert api_key_count == 0


def test_invalid_api_key_cannot_authenticate_provisioned_tenant(
    db_session,
):
    provision_tenant(
        db=db_session,
        name="Test Store",
        slug="test-store",
    )

    with pytest.raises(AuthenticationError):
        authenticate_api_key(
            db=db_session,
            raw_api_key="bamo_live_invalid_key",
        )
