
from decimal import Decimal
from uuid import uuid4

import pytest

from sqlalchemy import create_engine, event as sqlalchemy_event, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.database.base import Base
from bamo.database.models import Customer, Event, Product, Tenant


@pytest.fixture
def db_session():
    """Create an isolated SQLite database with FK enforcement enabled."""

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @sqlalchemy_event.listens_for(engine, "connect")
    def enable_foreign_keys(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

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


def create_test_tenant(db_session, slug):
    tenant = Tenant(
        name=f"{slug} Store",
        slug=slug,
    )

    db_session.add(tenant)
    db_session.commit()

    return tenant


def create_test_product(
    db_session,
    tenant_id,
    external_id="product-001",
):
    product = Product(
        tenant_id=tenant_id,
        external_id=external_id,
        title="Test Product",
        price=Decimal("100.00"),
        currency="ETB",
        stock=10,
    )

    db_session.add(product)
    db_session.commit()

    return product


def create_test_customer(
    db_session,
    tenant_id,
    external_id="customer-001",
):
    customer = Customer(
        tenant_id=tenant_id,
        external_id=external_id,
        email=f"{external_id}@example.com",
        display_name="Test Customer",
    )

    db_session.add(customer)
    db_session.commit()

    return customer


def create_test_event(
    db_session,
    tenant_id,
    product_id,
    customer_id=None,
):
    event_record = Event(
        tenant_id=tenant_id,
        product_id=product_id,
        customer_id=customer_id,
        event_type="view",
        session_id="test-session-001",
        event_metadata={},
    )

    db_session.add(event_record)
    db_session.commit()

    return event_record


def test_valid_same_tenant_event_can_be_created(db_session):
    tenant = create_test_tenant(
        db_session,
        "electronics-store",
    )

    product = create_test_product(
        db_session,
        tenant.id,
    )

    customer = create_test_customer(
        db_session,
        tenant.id,
    )

    event_record = create_test_event(
        db_session,
        tenant.id,
        product.id,
        customer.id,
    )

    assert event_record.id is not None
    assert event_record.tenant_id == tenant.id
    assert event_record.product_id == product.id
    assert event_record.customer_id == customer.id
    assert event_record.event_type == "view"


def test_event_cannot_reference_another_tenants_product(db_session):
    first_tenant = create_test_tenant(
        db_session,
        "electronics-store",
    )

    second_tenant = create_test_tenant(
        db_session,
        "fashion-store",
    )

    foreign_product = create_test_product(
        db_session,
        second_tenant.id,
    )

    invalid_event = Event(
        tenant_id=first_tenant.id,
        product_id=foreign_product.id,
        event_type="view",
    )

    db_session.add(invalid_event)

    with pytest.raises(IntegrityError):
        db_session.commit()

    db_session.rollback()

    saved_event = db_session.scalar(
        select(Event).where(
            Event.tenant_id == first_tenant.id
        )
    )

    assert saved_event is None


def test_event_cannot_reference_another_tenants_customer(db_session):
    first_tenant = create_test_tenant(
        db_session,
        "electronics-store",
    )

    second_tenant = create_test_tenant(
        db_session,
        "fashion-store",
    )

    product = create_test_product(
        db_session,
        first_tenant.id,
    )

    foreign_customer = create_test_customer(
        db_session,
        second_tenant.id,
    )

    invalid_event = Event(
        tenant_id=first_tenant.id,
        product_id=product.id,
        customer_id=foreign_customer.id,
        event_type="view",
    )

    db_session.add(invalid_event)

    with pytest.raises(IntegrityError):
        db_session.commit()

    db_session.rollback()

    saved_event = db_session.scalar(
        select(Event).where(
            Event.tenant_id == first_tenant.id
        )
    )

    assert saved_event is None


def test_customer_with_recorded_events_cannot_be_deleted(
    db_session,
):
    tenant = create_test_tenant(
        db_session,
        "electronics-store",
    )

    product = create_test_product(
        db_session,
        tenant.id,
    )

    customer = create_test_customer(
        db_session,
        tenant.id,
    )

    customer_id = customer.id

    event_record = create_test_event(
        db_session,
        tenant.id,
        product.id,
        customer.id,
    )

    event_id = event_record.id

    db_session.delete(customer)

    with pytest.raises(IntegrityError):
        db_session.commit()

    db_session.rollback()

    saved_customer = db_session.get(Customer, customer_id)
    saved_event = db_session.get(Event, event_id)

    assert saved_customer is not None
    assert saved_event is not None
    assert saved_event.customer_id == customer_id
    assert saved_event.tenant_id == tenant.id


def test_customer_without_events_can_be_deleted(db_session):
    tenant = create_test_tenant(
        db_session,
        "electronics-store",
    )

    customer = create_test_customer(
        db_session,
        tenant.id,
    )

    customer_id = customer.id

    db_session.delete(customer)
    db_session.commit()

    assert db_session.get(Customer, customer_id) is None


def test_deactivating_customer_preserves_historical_events(
    db_session,
):
    tenant = create_test_tenant(
        db_session,
        "electronics-store",
    )

    product = create_test_product(
        db_session,
        tenant.id,
    )

    customer = create_test_customer(
        db_session,
        tenant.id,
    )

    customer_id = customer.id

    event_record = create_test_event(
        db_session,
        tenant.id,
        product.id,
        customer.id,
    )

    event_id = event_record.id

    customer.is_active = False
    db_session.commit()

    saved_customer = db_session.get(Customer, customer_id)
    saved_event = db_session.get(Event, event_id)

    assert saved_customer is not None
    assert saved_customer.is_active is False
    assert saved_event is not None
    assert saved_event.customer_id == customer_id
    assert saved_event.tenant_id == tenant.id


def test_deleting_product_with_recorded_event_is_rejected(
    db_session,
):
    tenant = create_test_tenant(
        db_session,
        "electronics-store",
    )

    product = create_test_product(
        db_session,
        tenant.id,
    )

    product_id = product.id

    create_test_event(
        db_session,
        tenant.id,
        product.id,
    )

    db_session.delete(product)

    with pytest.raises(IntegrityError):
        db_session.commit()

    db_session.rollback()

    saved_product = db_session.get(Product, product_id)

    assert saved_product is not None
    assert saved_product.tenant_id == tenant.id

    saved_event = db_session.scalar(
        select(Event).where(
            Event.product_id == product_id
        )
    )

    assert saved_event is not None


def test_event_cannot_reference_nonexistent_tenant(db_session):
    event_record = Event(
        tenant_id=uuid4(),
        product_id=uuid4(),
        event_type="view",
    )

    db_session.add(event_record)

    with pytest.raises(IntegrityError):
        db_session.commit()

    db_session.rollback()
