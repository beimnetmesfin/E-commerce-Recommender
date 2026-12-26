
from datetime import datetime, timezone
from uuid import uuid4

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.database.base import Base
from bamo.database.models import Customer, Event, Product, Tenant
from bamo.ml.user_profiles.builder import UserProfileBuilder


class FakeEmbeddingService:
    """Deterministic embedding service for profile tests."""

    dimension = 3

    def __init__(self):
        self.encoded_texts = []

    def encode(self, texts, batch_size=32):
        self.encoded_texts.extend(texts)

        embeddings = []

        for text in texts:
            if "Product A" in text:
                embeddings.append([1.0, 0.0, 0.0])
            elif "Product B" in text:
                embeddings.append([0.0, 1.0, 0.0])
            else:
                embeddings.append([1.0, 0.0, 0.0])

        return np.asarray(embeddings, dtype=np.float32)


@pytest.fixture
def db_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(engine)

    testing_session = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    with testing_session() as session:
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
def customer(db_session, tenants):
    tenant_a, _ = tenants

    customer = Customer(
        tenant_id=tenant_a.id,
        external_id=f"customer-{uuid4().hex[:8]}",
        is_active=True,
    )

    db_session.add(customer)
    db_session.flush()

    return customer


@pytest.fixture
def embedding_service():
    return FakeEmbeddingService()


@pytest.fixture
def builder(embedding_service):
    return UserProfileBuilder(embedding_service)


def create_product(
    db_session,
    tenant_id,
    title="Test product",
    active=True,
):
    product = Product(
        tenant_id=tenant_id,
        external_id=str(uuid4()),
        title=title,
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
    customer_id,
    product_id,
    event_type,
):
    event = Event(
        tenant_id=tenant_id,
        customer_id=customer_id,
        product_id=product_id,
        event_type=event_type,
        occurred_at=datetime.now(timezone.utc),
        event_metadata={},
    )

    db_session.add(event)
    db_session.flush()

    return event


def test_builds_normalized_profile_vector(
    db_session,
    tenants,
    customer,
    builder,
):
    tenant_a, _ = tenants

    product_a = create_product(
        db_session,
        tenant_a.id,
        title="Product A",
    )

    product_b = create_product(
        db_session,
        tenant_a.id,
        title="Product B",
    )

    create_event(
        db_session,
        tenant_a.id,
        customer.id,
        product_a.id,
        "purchase",
    )

    create_event(
        db_session,
        tenant_a.id,
        customer.id,
        product_b.id,
        "view",
    )

    profile = builder.build(
        db_session,
        tenant_a.id,
        customer.id,
    )

    assert profile is not None
    assert profile.embedding.shape == (1, 3)
    assert profile.embedding.dtype == np.float32

    assert np.linalg.norm(profile.embedding) == pytest.approx(1.0)

    # Purchase weight 5, view weight 1.
    expected = np.array([5.0, 1.0, 0.0], dtype=np.float32)
    expected /= np.linalg.norm(expected)

    np.testing.assert_allclose(
        profile.embedding[0],
        expected,
        atol=1e-6,
    )


def test_aggregates_multiple_events_for_same_product(
    db_session,
    tenants,
    customer,
    builder,
):
    tenant_a, _ = tenants

    product_a = create_product(
        db_session,
        tenant_a.id,
        title="Product A",
    )

    product_b = create_product(
        db_session,
        tenant_a.id,
        title="Product B",
    )

    # Product A: view + click + purchase = 8.
    create_event(
        db_session, tenant_a.id, customer.id, product_a.id, "view"
    )
    create_event(
        db_session, tenant_a.id, customer.id, product_a.id, "click"
    )
    create_event(
        db_session, tenant_a.id, customer.id, product_a.id, "purchase"
    )

    # Product B: view = 1.
    create_event(
        db_session, tenant_a.id, customer.id, product_b.id, "view"
    )

    profile = builder.build(
        db_session,
        tenant_a.id,
        customer.id,
    )

    expected = np.array([8.0, 1.0, 0.0], dtype=np.float32)
    expected /= np.linalg.norm(expected)

    np.testing.assert_allclose(
        profile.embedding[0],
        expected,
        atol=1e-6,
    )

    assert len(profile.interacted_product_ids) == 2


def test_returns_only_customer_interacted_product_ids(
    db_session,
    tenants,
    customer,
    builder,
):
    tenant_a, _ = tenants

    product_a = create_product(db_session, tenant_a.id)
    product_b = create_product(db_session, tenant_a.id)
    product_c = create_product(db_session, tenant_a.id)

    create_event(
        db_session, tenant_a.id, customer.id, product_a.id, "view"
    )
    create_event(
        db_session, tenant_a.id, customer.id, product_b.id, "purchase"
    )

    profile = builder.build(
        db_session,
        tenant_a.id,
        customer.id,
    )

    assert set(profile.interacted_product_ids) == {
        product_a.id,
        product_b.id,
    }

    assert product_c.id not in profile.interacted_product_ids


def test_does_not_include_another_tenants_products(
    db_session,
    tenants,
    customer,
    builder,
):
    tenant_a, tenant_b = tenants

    product_a = create_product(db_session, tenant_a.id)
    product_b = create_product(db_session, tenant_b.id)

    other_customer = Customer(
        tenant_id=tenant_b.id,
        external_id=f"customer-{uuid4().hex[:8]}",
        is_active=True,
    )

    db_session.add(other_customer)
    db_session.flush()

    create_event(
        db_session, tenant_a.id, customer.id, product_a.id, "purchase"
    )

    create_event(
        db_session,
        tenant_b.id,
        other_customer.id,
        product_b.id,
        "purchase",
    )

    profile = builder.build(
        db_session,
        tenant_a.id,
        customer.id,
    )

    assert profile is not None
    assert profile.interacted_product_ids == (product_a.id,)


def test_returns_none_for_inactive_customer(
    db_session,
    tenants,
    builder,
):
    tenant_a, _ = tenants

    inactive_customer = Customer(
        tenant_id=tenant_a.id,
        external_id=f"inactive-{uuid4().hex[:8]}",
        is_active=False,
    )

    db_session.add(inactive_customer)
    db_session.flush()

    profile = builder.build(
        db_session,
        tenant_a.id,
        inactive_customer.id,
    )

    assert profile is None


def test_returns_none_for_customer_from_another_tenant(
    db_session,
    tenants,
    customer,
    builder,
):
    _, tenant_b = tenants

    profile = builder.build(
        db_session,
        tenant_b.id,
        customer.id,
    )

    assert profile is None


def test_returns_none_when_customer_has_no_history(
    db_session,
    tenants,
    customer,
    builder,
):
    tenant_a, _ = tenants

    profile = builder.build(
        db_session,
        tenant_a.id,
        customer.id,
    )

    assert profile is None


def test_returns_none_when_only_interacted_product_is_inactive(
    db_session,
    tenants,
    customer,
    builder,
):
    tenant_a, _ = tenants

    product = create_product(
        db_session,
        tenant_a.id,
        active=False,
    )

    create_event(
        db_session,
        tenant_a.id,
        customer.id,
        product.id,
        "purchase",
    )

    profile = builder.build(
        db_session,
        tenant_a.id,
        customer.id,
    )

    assert profile is None


def test_profile_uses_history_limit_but_preserves_all_exclusion_ids(
    db_session,
    tenants,
    customer,
    embedding_service,
):
    tenant_a, _ = tenants

    products = [
        create_product(
            db_session,
            tenant_a.id,
            title=f"History product {index}",
        )
        for index in range(150)
    ]

    for product in products:
        create_event(
            db_session,
            tenant_a.id,
            customer.id,
            product.id,
            "view",
        )

    profile_builder = UserProfileBuilder(
        embedding_service,
        max_history_products=100,
    )

    profile = profile_builder.build(
        db_session,
        tenant_a.id,
        customer.id,
    )

    assert profile is not None

    # Only 100 product embeddings are needed.
    assert len(embedding_service.encoded_texts) == 100

    # All 150 interacted products must be excluded later.
    assert len(profile.interacted_product_ids) == 150

    assert set(profile.interacted_product_ids) == {
        product.id for product in products
    }


@pytest.mark.parametrize(
    "limit",
    [0, -1, True, 1.5, "100"],
)
def test_rejects_invalid_history_limit(
    embedding_service,
    limit,
):
    with pytest.raises(
        ValueError,
        match="Maximum history products must be a positive integer",
    ):
        UserProfileBuilder(
            embedding_service,
            max_history_products=limit,
        )


def test_rejects_invalid_tenant_id(
    db_session,
    customer,
    builder,
):
    with pytest.raises(ValueError, match="Invalid tenant ID"):
        builder.build(
            db_session,
            "not-a-uuid",
            customer.id,
        )


def test_rejects_invalid_customer_id(
    db_session,
    tenants,
    builder,
):
    tenant_a, _ = tenants

    with pytest.raises(ValueError, match="Invalid customer ID"):
        builder.build(
            db_session,
            tenant_a.id,
            "not-a-uuid",
        )

def test_ignores_event_for_product_owned_by_another_tenant(
    db_session,
    tenants,
    customer,
    builder,
    embedding_service,
):
    tenant_a, tenant_b = tenants

    product_a = create_product(
        db_session,
        tenant_a.id,
        title="Product A",
    )

    foreign_product = create_product(
        db_session,
        tenant_b.id,
        title="Product B",
    )

    create_event(
        db_session,
        tenant_a.id,
        customer.id,
        product_a.id,
        "purchase",
    )

    # Simulate malformed event data with a tenant-A event pointing to
    # a tenant-B product. SQLite may permit this if FK enforcement is off.
    create_event(
        db_session,
        tenant_a.id,
        customer.id,
        foreign_product.id,
        "purchase",
    )

    profile = builder.build(
        db_session,
        tenant_a.id,
        customer.id,
    )

    assert profile is not None
    assert profile.interacted_product_ids == (product_a.id,)

    # Only Product A should have been embedded into Tenant A's profile.
    assert len(embedding_service.encoded_texts) == 1
    assert "Product A" in embedding_service.encoded_texts[0]
    assert "Product B" not in embedding_service.encoded_texts[0]
