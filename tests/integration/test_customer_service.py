
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.database.base import Base
from bamo.database.models.tenant import Tenant
from bamo.database.models.customer import Customer

from bamo.customers.service import (
    create_customer,
    get_customer,
    list_customers,
    update_customer,
    delete_customer,
    count_customers,
    CustomerAlreadyExistsError,
    CustomerNotFoundError,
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
    tenant_a = Tenant(name="Company A", slug="company-a")
    tenant_b = Tenant(name="Company B", slug="company-b")

    db_session.add_all([tenant_a, tenant_b])
    db_session.flush()

    return tenant_a, tenant_b


def customer_data(external_id="CUSTOMER-001"):
    return {
        "external_id": external_id,
        "email": "customer@example.com",
        "display_name": "Test Customer",
    }


# --------------------------------------------------
# CREATE CUSTOMER TESTS
# --------------------------------------------------

def test_create_customer_commits_to_database(db_session, two_tenants):
    tenant_a, _ = two_tenants

    customer = create_customer(
        db_session,
        tenant_a.id,
        customer_data(),
    )

    stored_customer = db_session.scalar(
        select(Customer).where(Customer.id == customer.id)
    )

    assert stored_customer is not None
    assert stored_customer.tenant_id == tenant_a.id
    assert stored_customer.external_id == "CUSTOMER-001"


def test_create_duplicate_customer_raises_error(db_session, two_tenants):
    tenant_a, _ = two_tenants

    create_customer(db_session, tenant_a.id, customer_data())

    with pytest.raises(CustomerAlreadyExistsError):
        create_customer(db_session, tenant_a.id, customer_data())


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


# --------------------------------------------------
# GET CUSTOMER TESTS
# --------------------------------------------------

def test_get_customer_successfully(db_session, two_tenants):
    tenant_a, _ = two_tenants

    created = create_customer(
        db_session,
        tenant_a.id,
        customer_data(),
    )

    result = get_customer(
        db_session,
        tenant_a.id,
        created.id,
    )

    assert result.id == created.id
    assert result.display_name == "Test Customer"


def test_get_missing_customer_raises_error(db_session, two_tenants):
    tenant_a, _ = two_tenants

    with pytest.raises(CustomerNotFoundError):
        get_customer(db_session, tenant_a.id, uuid4())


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

    with pytest.raises(CustomerNotFoundError):
        get_customer(db_session, tenant_a.id, customer.id)


# --------------------------------------------------
# LIST AND COUNT TESTS
# --------------------------------------------------

def test_list_customers_is_tenant_scoped(db_session, two_tenants):
    tenant_a, tenant_b = two_tenants

    create_customer(db_session, tenant_a.id, customer_data("A-001"))
    create_customer(db_session, tenant_a.id, customer_data("A-002"))
    create_customer(db_session, tenant_b.id, customer_data("B-001"))

    customers = list_customers(db_session, tenant_a.id)

    assert len(customers) == 2
    assert all(
        customer.tenant_id == tenant_a.id
        for customer in customers
    )


def test_list_customers_supports_active_filter(db_session, two_tenants):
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

    customers = list_customers(
        db_session,
        tenant_a.id,
        is_active=True,
    )

    assert len(customers) == 1
    assert customers[0].external_id == "ACTIVE-001"


def test_list_customers_supports_pagination(db_session, two_tenants):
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


def test_count_customers_is_tenant_scoped(db_session, two_tenants):
    tenant_a, tenant_b = two_tenants

    create_customer(db_session, tenant_a.id, customer_data("A-001"))
    create_customer(db_session, tenant_a.id, customer_data("A-002"))
    create_customer(db_session, tenant_b.id, customer_data("B-001"))

    assert count_customers(db_session, tenant_a.id) == 2
    assert count_customers(db_session, tenant_b.id) == 1


def test_count_customers_supports_active_filter(db_session, two_tenants):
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


# --------------------------------------------------
# UPDATE CUSTOMER TESTS
# --------------------------------------------------

def test_update_customer_successfully(db_session, two_tenants):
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

    assert updated.email == "updated@example.com"
    assert updated.display_name == "Updated Customer"


def test_update_missing_customer_raises_error(db_session, two_tenants):
    tenant_a, _ = two_tenants

    with pytest.raises(CustomerNotFoundError):
        update_customer(
            db_session,
            tenant_a.id,
            uuid4(),
            {"display_name": "Updated Customer"},
        )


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

    with pytest.raises(CustomerNotFoundError):
        update_customer(
            db_session,
            tenant_a.id,
            customer.id,
            {"display_name": "Unauthorized Update"},
        )

    assert customer.display_name == "Test Customer"


def test_empty_update_is_rejected(db_session, two_tenants):
    tenant_a, _ = two_tenants

    customer = create_customer(
        db_session,
        tenant_a.id,
        customer_data(),
    )

    with pytest.raises(ValueError):
        update_customer(
            db_session,
            tenant_a.id,
            customer.id,
            {},
        )


def test_failed_update_rolls_back_transaction(
    db_session,
    two_tenants,
    monkeypatch,
):
    import bamo.customers.service as customer_service

    tenant_a, _ = two_tenants

    customer = create_customer(
        db_session,
        tenant_a.id,
        customer_data(),
    )

    def failing_update(*args, **kwargs):
        customer.display_name = "Temporary Change"
        db_session.flush()
        raise RuntimeError("Simulated database failure")

    monkeypatch.setattr(
        customer_service,
        "repository_update_customer",
        failing_update,
    )

    with pytest.raises(RuntimeError):
        update_customer(
            db_session,
            tenant_a.id,
            customer.id,
            {"display_name": "Updated Customer"},
        )

    db_session.expire_all()

    stored_customer = db_session.scalar(
        select(Customer).where(Customer.id == customer.id)
    )

    assert stored_customer.display_name == "Test Customer"


# --------------------------------------------------
# DELETE CUSTOMER TESTS
# --------------------------------------------------

def test_delete_customer_successfully(db_session, two_tenants):
    tenant_a, _ = two_tenants

    customer = create_customer(
        db_session,
        tenant_a.id,
        customer_data(),
    )

    delete_customer(db_session, tenant_a.id, customer.id)

    with pytest.raises(CustomerNotFoundError):
        get_customer(db_session, tenant_a.id, customer.id)


def test_delete_missing_customer_raises_error(db_session, two_tenants):
    tenant_a, _ = two_tenants

    with pytest.raises(CustomerNotFoundError):
        delete_customer(db_session, tenant_a.id, uuid4())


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

    with pytest.raises(CustomerNotFoundError):
        delete_customer(db_session, tenant_a.id, customer.id)

    assert get_customer(
        db_session,
        tenant_b.id,
        customer.id,
    ).id == customer.id
