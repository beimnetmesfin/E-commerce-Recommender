
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.database.base import Base
from bamo.database.models.tenant import Tenant
from bamo.database.models.customer import Customer
from bamo.customers.repository import (
    create_customer,
    get_customer_by_id,
    get_customer_by_external_id,
    list_customers,
    update_customer,
    delete_customer,
    count_customers,
)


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
        slug="company-a",
    )

    tenant_b = Tenant(
        name="Company B",
        slug="company-b",
    )

    db_session.add_all([tenant_a, tenant_b])
    db_session.flush()

    return tenant_a, tenant_b


def customer_data(external_id="CUSTOMER-001"):
    return {
        "external_id": external_id,
        "email": "customer@example.com",
        "display_name": "Test Customer",
    }


def test_create_customer(db_session, two_tenants):
    tenant_a, _ = two_tenants

    customer = create_customer(
        db=db_session,
        tenant_id=tenant_a.id,
        customer_data=customer_data(),
    )

    assert customer.id is not None
    assert customer.tenant_id == tenant_a.id
    assert customer.external_id == "CUSTOMER-001"
    assert customer.email == "customer@example.com"
    assert customer.display_name == "Test Customer"
    assert customer.is_active is True


def test_get_customer_by_id(db_session, two_tenants):
    tenant_a, _ = two_tenants

    customer = create_customer(
        db_session,
        tenant_a.id,
        customer_data(),
    )

    result = get_customer_by_id(
        db_session,
        tenant_a.id,
        customer.id,
    )

    assert result is not None
    assert result.id == customer.id


def test_tenant_cannot_get_another_tenants_customer(
    db_session,
    two_tenants,
):
    tenant_a, tenant_b = two_tenants

    customer = create_customer(
        db_session,
        tenant_b.id,
        customer_data(),
    )

    result = get_customer_by_id(
        db_session,
        tenant_a.id,
        customer.id,
    )

    assert result is None


def test_get_customer_by_external_id(db_session, two_tenants):
    tenant_a, _ = two_tenants

    create_customer(
        db_session,
        tenant_a.id,
        customer_data(),
    )

    result = get_customer_by_external_id(
        db_session,
        tenant_a.id,
        "CUSTOMER-001",
    )

    assert result is not None
    assert result.external_id == "CUSTOMER-001"


def test_same_external_id_allowed_for_different_tenants(
    db_session,
    two_tenants,
):
    tenant_a, tenant_b = two_tenants

    customer_a = create_customer(
        db_session,
        tenant_a.id,
        customer_data("SHARED-001"),
    )

    customer_b = create_customer(
        db_session,
        tenant_b.id,
        customer_data("SHARED-001"),
    )

    assert customer_a.id != customer_b.id
    assert customer_a.tenant_id != customer_b.tenant_id


def test_list_customers_only_returns_tenant_customers(
    db_session,
    two_tenants,
):
    tenant_a, tenant_b = two_tenants

    create_customer(
        db_session,
        tenant_a.id,
        customer_data("A-001"),
    )

    create_customer(
        db_session,
        tenant_a.id,
        customer_data("A-002"),
    )

    create_customer(
        db_session,
        tenant_b.id,
        customer_data("B-001"),
    )

    customers = list_customers(
        db_session,
        tenant_a.id,
    )

    assert len(customers) == 2
    assert all(
        customer.tenant_id == tenant_a.id
        for customer in customers
    )


def test_list_customers_supports_active_filter(
    db_session,
    two_tenants,
):
    tenant_a, _ = two_tenants

    active_customer = create_customer(
        db_session,
        tenant_a.id,
        customer_data("ACTIVE-001"),
    )

    inactive_customer = create_customer(
        db_session,
        tenant_a.id,
        customer_data("INACTIVE-001"),
    )

    update_customer(
        db_session,
        tenant_a.id,
        inactive_customer.id,
        {"is_active": False},
    )

    customers = list_customers(
        db_session,
        tenant_a.id,
        is_active=True,
    )

    assert len(customers) == 1
    assert customers[0].id == active_customer.id


def test_list_customers_supports_pagination(
    db_session,
    two_tenants,
):
    tenant_a, _ = two_tenants

    for index in range(3):
        create_customer(
            db_session,
            tenant_a.id,
            customer_data(f"CUSTOMER-{index}"),
        )

    customers = list_customers(
        db_session,
        tenant_a.id,
        limit=2,
        offset=1,
    )

    assert len(customers) == 2


def test_update_customer(db_session, two_tenants):
    tenant_a, _ = two_tenants

    customer = create_customer(
        db_session,
        tenant_a.id,
        customer_data(),
    )

    updated = update_customer(
        db_session,
        tenant_a.id,
        customer.id,
        {
            "email": "updated@example.com",
            "display_name": "Updated Customer",
        },
    )

    assert updated is not None
    assert updated.email == "updated@example.com"
    assert updated.display_name == "Updated Customer"


def test_tenant_cannot_update_another_tenants_customer(
    db_session,
    two_tenants,
):
    tenant_a, tenant_b = two_tenants

    customer = create_customer(
        db_session,
        tenant_b.id,
        customer_data(),
    )

    updated = update_customer(
        db_session,
        tenant_a.id,
        customer.id,
        {"display_name": "Unauthorized Update"},
    )

    assert updated is None
    assert customer.display_name == "Test Customer"


def test_update_cannot_change_tenant_id(
    db_session,
    two_tenants,
):
    tenant_a, tenant_b = two_tenants

    customer = create_customer(
        db_session,
        tenant_a.id,
        customer_data(),
    )

    updated = update_customer(
        db_session,
        tenant_a.id,
        customer.id,
        {"tenant_id": tenant_b.id},
    )

    assert updated is not None
    assert updated.tenant_id == tenant_a.id


def test_update_cannot_change_external_id(
    db_session,
    two_tenants,
):
    tenant_a, _ = two_tenants

    customer = create_customer(
        db_session,
        tenant_a.id,
        customer_data(),
    )

    updated = update_customer(
        db_session,
        tenant_a.id,
        customer.id,
        {"external_id": "CHANGED-001"},
    )

    assert updated is not None
    assert updated.external_id == "CUSTOMER-001"


def test_delete_customer(db_session, two_tenants):
    tenant_a, _ = two_tenants

    customer = create_customer(
        db_session,
        tenant_a.id,
        customer_data(),
    )

    deleted = delete_customer(
        db_session,
        tenant_a.id,
        customer.id,
    )

    assert deleted is True

    result = get_customer_by_id(
        db_session,
        tenant_a.id,
        customer.id,
    )

    assert result is None


def test_tenant_cannot_delete_another_tenants_customer(
    db_session,
    two_tenants,
):
    tenant_a, tenant_b = two_tenants

    customer = create_customer(
        db_session,
        tenant_b.id,
        customer_data(),
    )

    deleted = delete_customer(
        db_session,
        tenant_a.id,
        customer.id,
    )

    assert deleted is False

    assert get_customer_by_id(
        db_session,
        tenant_b.id,
        customer.id,
    ) is not None


def test_count_customers_only_counts_tenant_customers(
    db_session,
    two_tenants,
):
    tenant_a, tenant_b = two_tenants

    create_customer(
        db_session,
        tenant_a.id,
        customer_data("A-001"),
    )

    create_customer(
        db_session,
        tenant_a.id,
        customer_data("A-002"),
    )

    create_customer(
        db_session,
        tenant_b.id,
        customer_data("B-001"),
    )

    assert count_customers(db_session, tenant_a.id) == 2
    assert count_customers(db_session, tenant_b.id) == 1


def test_count_customers_supports_active_filter(
    db_session,
    two_tenants,
):
    tenant_a, _ = two_tenants

    create_customer(
        db_session,
        tenant_a.id,
        customer_data("ACTIVE-001"),
    )

    inactive_customer = create_customer(
        db_session,
        tenant_a.id,
        customer_data("INACTIVE-001"),
    )

    update_customer(
        db_session,
        tenant_a.id,
        inactive_customer.id,
        {"is_active": False},
    )

    assert count_customers(
        db_session,
        tenant_a.id,
        is_active=True,
    ) == 1

    assert count_customers(
        db_session,
        tenant_a.id,
        is_active=False,
    ) == 1


def test_create_customer_ignores_tenant_id_in_customer_data(
    db_session,
    two_tenants,
):
    tenant_a, tenant_b = two_tenants

    data = customer_data()
    data["tenant_id"] = tenant_b.id

    customer = create_customer(
        db_session,
        tenant_a.id,
        data,
    )

    assert customer.tenant_id == tenant_a.id
