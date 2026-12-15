from uuid import uuid4

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from bamo.caching.generation import (
    TenantCacheGenerationError,
    bump_recommendation_cache_generation,
    get_recommendation_cache_generation,
)
from bamo.database.models.tenant import Tenant


@pytest.fixture
def db():
    engine = create_engine("sqlite://")

    Tenant.__table__.create(engine)

    session_factory = sessionmaker(
        bind=engine,
        expire_on_commit=False,
    )

    session = session_factory()

    tenant_a = Tenant(
        name="Tenant A",
        slug="tenant-a",
    )
    tenant_b = Tenant(
        name="Tenant B",
        slug="tenant-b",
    )

    session.add_all([tenant_a, tenant_b])
    session.commit()

    try:
        yield session, tenant_a.id, tenant_b.id
    finally:
        session.close()
        engine.dispose()


def test_new_tenant_starts_with_generation_zero(db):
    session, tenant_a_id, _ = db

    generation = get_recommendation_cache_generation(
        session,
        tenant_a_id,
    )

    assert generation == 0


def test_generation_increments_atomically(db):
    session, tenant_a_id, _ = db

    first = bump_recommendation_cache_generation(
        session,
        tenant_a_id,
    )
    second = bump_recommendation_cache_generation(
        session,
        tenant_a_id,
    )

    assert first == 1
    assert second == 2

    session.commit()

    assert get_recommendation_cache_generation(
        session,
        tenant_a_id,
    ) == 2


def test_generation_update_does_not_affect_another_tenant(db):
    session, tenant_a_id, tenant_b_id = db

    bump_recommendation_cache_generation(
        session,
        tenant_a_id,
    )
    session.commit()

    assert get_recommendation_cache_generation(
        session,
        tenant_a_id,
    ) == 1

    assert get_recommendation_cache_generation(
        session,
        tenant_b_id,
    ) == 0


def test_generation_increment_rolls_back_with_transaction(db):
    session, tenant_a_id, _ = db

    bump_recommendation_cache_generation(
        session,
        tenant_a_id,
    )

    session.rollback()

    assert get_recommendation_cache_generation(
        session,
        tenant_a_id,
    ) == 0


def test_missing_tenant_raises_generation_error(db):
    session, _, _ = db

    with pytest.raises(TenantCacheGenerationError):
        bump_recommendation_cache_generation(
            session,
            uuid4(),
        )

    session.rollback()


def test_missing_tenant_cannot_read_generation(db):
    session, _, _ = db

    with pytest.raises(TenantCacheGenerationError):
        get_recommendation_cache_generation(
            session,
            uuid4(),
        )