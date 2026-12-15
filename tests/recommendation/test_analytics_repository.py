
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.database.base import Base
from bamo.database.models import Event, Product, Tenant
from bamo.recommendation.analytics.repository import (
    get_trending_products,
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


def create_product(
    db_session,
    tenant_id,
    *,
    active=True,
    product_id=None,
):
    product = Product(
        id=product_id or uuid4(),
        tenant_id=tenant_id,
        external_id=str(uuid4()),
        title="Test product",
        description="Test description",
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
    event_record = Event(
        tenant_id=tenant_id,
        product_id=product_id,
        event_type=event_type,
        occurred_at=occurred_at,
        event_metadata={},
    )

    db_session.add(event_record)
    db_session.flush()

    return event_record


@pytest.fixture
def time_window():
    now = datetime.now(timezone.utc)

    return {
        "now": now,
        "since": now - timedelta(days=7),
    }


def test_calculates_weighted_popularity_scores(
    db_session,
    tenants,
    time_window,
):
    tenant_a, _ = tenants
    since = time_window["since"]

    product_a = create_product(db_session, tenant_a.id)
    product_b = create_product(db_session, tenant_a.id)

    # Product A: view (1) + click (2) + purchase (5) = 8
    create_event(db_session, tenant_a.id, product_a.id, "view", since)
    create_event(db_session, tenant_a.id, product_a.id, "click", since)
    create_event(db_session, tenant_a.id, product_a.id, "purchase", since)

    # Product B: like (3) + add_to_cart (4) = 7
    create_event(db_session, tenant_a.id, product_b.id, "like", since)
    create_event(
        db_session,
        tenant_a.id,
        product_b.id,
        "add_to_cart",
        since,
    )

    results = get_trending_products(
        db_session,
        tenant_a.id,
        since,
    )

    assert [(product.id, score) for product, score in results] == [
        (product_a.id, 8),
        (product_b.id, 7),
    ]


def test_excludes_events_before_time_window(
    db_session,
    tenants,
    time_window,
):
    tenant_a, _ = tenants
    since = time_window["since"]

    product = create_product(db_session, tenant_a.id)

    old_event_time = since - timedelta(seconds=1)

    create_event(
        db_session,
        tenant_a.id,
        product.id,
        "purchase",
        old_event_time,
    )

    results = get_trending_products(
        db_session,
        tenant_a.id,
        since,
    )

    assert results == []


def test_includes_event_exactly_at_window_boundary(
    db_session,
    tenants,
    time_window,
):
    tenant_a, _ = tenants
    since = time_window["since"]

    product = create_product(db_session, tenant_a.id)

    create_event(
        db_session,
        tenant_a.id,
        product.id,
        "purchase",
        since,
    )

    results = get_trending_products(
        db_session,
        tenant_a.id,
        since,
    )

    assert len(results) == 1
    assert results[0][0].id == product.id
    assert results[0][1] == 5


def test_returns_only_requested_tenant_products(
    db_session,
    tenants,
    time_window,
):
    tenant_a, tenant_b = tenants
    since = time_window["since"]

    product_a = create_product(db_session, tenant_a.id)
    product_b = create_product(db_session, tenant_b.id)

    create_event(
        db_session,
        tenant_a.id,
        product_a.id,
        "purchase",
        since,
    )

    create_event(
        db_session,
        tenant_b.id,
        product_b.id,
        "purchase",
        since,
    )

    results = get_trending_products(
        db_session,
        tenant_a.id,
        since,
    )

    assert [product.id for product, _ in results] == [
        product_a.id
    ]


def test_excludes_inactive_products(
    db_session,
    tenants,
    time_window,
):
    tenant_a, _ = tenants
    since = time_window["since"]

    active_product = create_product(
        db_session,
        tenant_a.id,
        active=True,
    )

    inactive_product = create_product(
        db_session,
        tenant_a.id,
        active=False,
    )

    create_event(
        db_session,
        tenant_a.id,
        active_product.id,
        "view",
        since,
    )

    create_event(
        db_session,
        tenant_a.id,
        inactive_product.id,
        "purchase",
        since,
    )

    results = get_trending_products(
        db_session,
        tenant_a.id,
        since,
    )

    assert [product.id for product, _ in results] == [
        active_product.id
    ]


def test_omits_products_without_qualifying_events(
    db_session,
    tenants,
    time_window,
):
    tenant_a, _ = tenants
    since = time_window["since"]

    product_with_event = create_product(db_session, tenant_a.id)
    create_product(db_session, tenant_a.id)

    create_event(
        db_session,
        tenant_a.id,
        product_with_event.id,
        "view",
        since,
    )

    results = get_trending_products(
        db_session,
        tenant_a.id,
        since,
    )

    assert len(results) == 1
    assert results[0][0].id == product_with_event.id


def test_orders_equal_scores_by_product_uuid(
    db_session,
    tenants,
    time_window,
):
    tenant_a, _ = tenants
    since = time_window["since"]

    product_ids = sorted([uuid4(), uuid4(), uuid4()])

    products = [
        create_product(
            db_session,
            tenant_a.id,
            product_id=product_id,
        )
        for product_id in reversed(product_ids)
    ]

    for product in products:
        create_event(
            db_session,
            tenant_a.id,
            product.id,
            "view",
            since,
        )

    results = get_trending_products(
        db_session,
        tenant_a.id,
        since,
    )

    assert [product.id for product, _ in results] == product_ids


def test_respects_result_limit(
    db_session,
    tenants,
    time_window,
):
    tenant_a, _ = tenants
    since = time_window["since"]

    products = [
        create_product(db_session, tenant_a.id)
        for _ in range(3)
    ]

    for product in products:
        create_event(
            db_session,
            tenant_a.id,
            product.id,
            "purchase",
            since,
        )

    results = get_trending_products(
        db_session,
        tenant_a.id,
        since,
        limit=2,
    )

    assert len(results) == 2


@pytest.mark.parametrize("limit", [0, -1, 101, True, 1.5, "10"])
def test_rejects_invalid_limit(
    db_session,
    tenants,
    time_window,
    limit,
):
    tenant_a, _ = tenants

    with pytest.raises(ValueError, match="Limit must be between 1 and 100"):
        get_trending_products(
            db_session,
            tenant_a.id,
            time_window["since"],
            limit=limit,
        )


def test_rejects_invalid_tenant_id(
    db_session,
    time_window,
):
    with pytest.raises(ValueError, match="Invalid tenant ID"):
        get_trending_products(
            db_session,
            "not-a-uuid",
            time_window["since"],
        )


@pytest.mark.parametrize(
    "since",
    [
        None,
        "2026-12-01",
        datetime(2026, 12, 1),
    ],
)
def test_rejects_invalid_since(
    db_session,
    tenants,
    since,
):
    tenant_a, _ = tenants

    with pytest.raises(ValueError):
        get_trending_products(
            db_session,
            tenant_a.id,
            since,
        )
