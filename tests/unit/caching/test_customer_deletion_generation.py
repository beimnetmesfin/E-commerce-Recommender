
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.caching.generation import (
    get_recommendation_cache_generation,
)
from bamo.customers.service import delete_customer
from bamo.database.base import Base
from bamo.database.models import Customer, Tenant
from bamo.customers.service import CustomerNotFoundError


@pytest.fixture
def db_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(connection, record):
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=engine)

    testing_session = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    with testing_session() as session:
        yield session

    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture
def two_tenants(db_session):
    tenant_a = Tenant(
        name="Company A",
        slug=f"company-a-{uuid4().hex[:8]}",
    )
    tenant_b = Tenant(
        name="Company B",
        slug=f"company-b-{uuid4().hex[:8]}",
    )

    db_session.add_all([tenant_a, tenant_b])
    db_session.commit()

    return tenant_a, tenant_b


def seed_customer(db_session, tenant_id):
    customer = Customer(
        tenant_id=tenant_id,
        external_id=f"CUSTOMER-{uuid4().hex[:8]}",
        email="customer@example.com",
        display_name="Test Customer",
        is_active=True,
    )

    db_session.add(customer)
    db_session.flush()

    return customer


def generation(db_session, tenant_id):
    return get_recommendation_cache_generation(
        db_session,
        tenant_id,
    )


def test_customer_deletion_increments_only_own_tenant_generation(
    db_session,
    two_tenants,
):
    tenant_a, tenant_b = two_tenants

    customer_a = seed_customer(db_session, tenant_a.id)
    seed_customer(db_session, tenant_b.id)
    db_session.commit()

    assert generation(db_session, tenant_a.id) == 0
    assert generation(db_session, tenant_b.id) == 0

    delete_customer(
        db_session,
        tenant_a.id,
        customer_a.id,
    )

    assert generation(db_session, tenant_a.id) == 1
    assert generation(db_session, tenant_b.id) == 0

    stored_customer = db_session.scalar(
        select(Customer).where(
            Customer.tenant_id == tenant_a.id,
            Customer.id == customer_a.id,
        )
    )

    assert stored_customer is None


def test_customer_deletion_generation_failure_rolls_back(
    db_session,
    two_tenants,
    monkeypatch,
):
    tenant_a, _ = two_tenants
    customer = seed_customer(db_session, tenant_a.id)
    db_session.commit()

    def fail_generation_bump(*args, **kwargs):
        raise RuntimeError("Simulated generation failure")

    monkeypatch.setattr(
        "bamo.customers.service.bump_recommendation_cache_generation",
        fail_generation_bump,
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated generation failure",
    ):
        delete_customer(
            db_session,
            tenant_a.id,
            customer.id,
        )

    stored_customer = db_session.scalar(
        select(Customer).where(
            Customer.tenant_id == tenant_a.id,
            Customer.id == customer.id,
        )
    )

    assert stored_customer is not None
    assert generation(db_session, tenant_a.id) == 0


def test_deleting_missing_customer_does_not_increment_generation(
    db_session,
    two_tenants,
):
    tenant_a, tenant_b = two_tenants

    with pytest.raises(CustomerNotFoundError):
        delete_customer(
            db_session,
            tenant_a.id,
            uuid4(),
        )

    assert generation(db_session, tenant_a.id) == 0
    assert generation(db_session, tenant_b.id) == 0
