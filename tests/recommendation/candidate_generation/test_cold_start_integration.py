
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.catalog.repository import list_active_products
from bamo.database.base import Base
from bamo.database.models import Event, Product, Tenant
from bamo.recommendation.candidate_generation.sources.cold_start import (
    ColdStartCandidateSource,
)
from bamo.recommendation.candidate_generation.sources.trending import (
    TrendingCandidateSource,
)


@pytest.fixture
def db_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(engine)

    TestingSession = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    with TestingSession() as session:
        yield session

    Base.metadata.drop_all(engine)
    engine.dispose()


@pytest.fixture
def tenants(db_session):
    tenant_a = Tenant(
        name="Tenant A",
        slug=f"tenant-a-{uuid4().hex[:8]}",
    )

    tenant_b = Tenant(
        name="Tenant B",
        slug=f"tenant-b-{uuid4().hex[:8]}",
    )

    db_session.add_all([tenant_a, tenant_b])
    db_session.flush()

    return tenant_a, tenant_b


@pytest.fixture
def fixed_now():
    return datetime.now(timezone.utc)


@pytest.fixture
def cold_start_source(fixed_now):
    trending_source = TrendingCandidateSource(
        clock=lambda: fixed_now,
    )

    return ColdStartCandidateSource(
        trending_source=trending_source,
        catalog_repository=list_active_products,
    )


def create_product(
    db_session,
    tenant_id,
    *,
    title="Test product",
    active=True,
):
    product = Product(
        id=uuid4(),
        tenant_id=tenant_id,
        external_id=str(uuid4()),
        title=title,
        description="Test product description",
        category="Electronics",
        subcategory="Accessories",
        price=100,
        currency="ETB",
        stock=10,
        is_active=active,
    )

    db_session.add(product)
    db_session.flush()

    return product


def create_event(
    db_session,
    tenant_id,
    product_id,
    event_type,
    occurred_at,
):
    event = Event(
        tenant_id=tenant_id,
        product_id=product_id,
        event_type=event_type,
        occurred_at=occurred_at,
        event_metadata={},
    )

    db_session.add(event)
    db_session.flush()

    return event


def test_combines_real_trending_and_catalog_products(
    db_session,
    tenants,
    fixed_now,
    cold_start_source,
):
    tenant_a, _ = tenants

    trending_product = create_product(
        db_session,
        tenant_a.id,
        title="Trending product",
    )

    catalog_product_a = create_product(
        db_session,
        tenant_a.id,
        title="Catalog product A",
    )

    catalog_product_b = create_product(
        db_session,
        tenant_a.id,
        title="Catalog product B",
    )

    create_event(
        db_session,
        tenant_a.id,
        trending_product.id,
        "purchase",
        fixed_now - timedelta(hours=1),
    )

    results = cold_start_source.retrieve_cold_start_products(
        db=db_session,
        tenant_id=tenant_a.id,
        limit=3,
    )

    assert len(results) == 3

    # Trending candidates must be returned before catalog candidates.
    assert results[0] == (trending_product, 5)

    # Catalog fallback products have no trending score.
    assert all(score is None for _, score in results[1:])

    returned_ids = [product.id for product, _ in results]

    assert len(returned_ids) == len(set(returned_ids))

    assert set(returned_ids) == {
        trending_product.id,
        catalog_product_a.id,
        catalog_product_b.id,
    }


def test_enforces_tenant_isolation_across_both_sources(
    db_session,
    tenants,
    fixed_now,
    cold_start_source,
):
    tenant_a, tenant_b = tenants

    tenant_a_product = create_product(
        db_session,
        tenant_a.id,
        title="Tenant A product",
    )

    tenant_b_product = create_product(
        db_session,
        tenant_b.id,
        title="Tenant B product",
    )

    create_event(
        db_session,
        tenant_a.id,
        tenant_a_product.id,
        "purchase",
        fixed_now - timedelta(hours=1),
    )

    create_event(
        db_session,
        tenant_b.id,
        tenant_b_product.id,
        "purchase",
        fixed_now - timedelta(hours=1),
    )

    results = cold_start_source.retrieve_cold_start_products(
        db=db_session,
        tenant_id=tenant_a.id,
        limit=10,
    )

    returned_ids = {
        product.id
        for product, _ in results
    }

    assert tenant_a_product.id in returned_ids
    assert tenant_b_product.id not in returned_ids

    assert all(
        product.tenant_id == tenant_a.id
        for product, _ in results
    )


def test_excludes_inactive_products_from_trending_and_catalog(
    db_session,
    tenants,
    fixed_now,
    cold_start_source,
):
    tenant_a, _ = tenants

    active_product = create_product(
        db_session,
        tenant_a.id,
        title="Active product",
        active=True,
    )

    inactive_product = create_product(
        db_session,
        tenant_a.id,
        title="Inactive product",
        active=False,
    )

    create_event(
        db_session,
        tenant_a.id,
        active_product.id,
        "view",
        fixed_now - timedelta(hours=1),
    )

    create_event(
        db_session,
        tenant_a.id,
        inactive_product.id,
        "purchase",
        fixed_now - timedelta(hours=1),
    )

    results = cold_start_source.retrieve_cold_start_products(
        db=db_session,
        tenant_id=tenant_a.id,
        limit=10,
    )

    returned_ids = {
        product.id
        for product, _ in results
    }

    assert active_product.id in returned_ids
    assert inactive_product.id not in returned_ids


def test_uses_catalog_when_no_trending_events_exist(
    db_session,
    tenants,
    cold_start_source,
):
    tenant_a, _ = tenants

    product_a = create_product(
        db_session,
        tenant_a.id,
        title="Catalog product A",
    )

    product_b = create_product(
        db_session,
        tenant_a.id,
        title="Catalog product B",
    )

    results = cold_start_source.retrieve_cold_start_products(
        db=db_session,
        tenant_id=tenant_a.id,
        limit=2,
    )

    assert len(results) == 2

    assert all(score is None for _, score in results)

    assert {
        product.id
        for product, _ in results
    } == {
        product_a.id,
        product_b.id,
    }


def test_returns_empty_when_tenant_has_no_active_products(
    db_session,
    tenants,
    cold_start_source,
):
    tenant_a, _ = tenants

    create_product(
        db_session,
        tenant_a.id,
        title="Inactive product",
        active=False,
    )

    results = cold_start_source.retrieve_cold_start_products(
        db=db_session,
        tenant_id=tenant_a.id,
        limit=10,
    )

    assert results == []
