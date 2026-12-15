
from datetime import datetime, timezone
from decimal import Decimal
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.caching.generation import (
    get_recommendation_cache_generation,
)
from bamo.database.base import Base
from bamo.database.models import Customer, Product, Tenant
from bamo.catalog.service import (
    create_product,
    update_product,
    delete_product,
)
from bamo.customers.service import update_customer
from bamo.events.service import create_event
from bamo.orders.service import create_order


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


def generation(db_session, tenant_id):
    return get_recommendation_cache_generation(
        db_session,
        tenant_id,
    )


def product_data(external_id="PRODUCT-001"):
    return {
        "external_id": external_id,
        "title": "Test Product",
        "description": "Test description",
        "category": "Electronics",
        "subcategory": "Accessories",
        "price": Decimal("100.00"),
        "currency": "USD",
        "stock": 20,
    }


def seed_product(db_session, tenant_id):
    product = Product(
        tenant_id=tenant_id,
        external_id="PRODUCT-001",
        title="Test Product",
        description="Test description",
        category="Electronics",
        subcategory="Accessories",
        price=Decimal("100.00"),
        currency="USD",
        stock=20,
        is_active=True,
    )

    db_session.add(product)
    db_session.flush()

    return product


def seed_customer(db_session, tenant_id):
    customer = Customer(
        tenant_id=tenant_id,
        external_id="CUSTOMER-001",
        email="customer@example.com",
        display_name="Test Customer",
        is_active=True,
    )

    db_session.add(customer)
    db_session.flush()

    return customer


# --------------------------------------------------
# PRODUCT GENERATION
# --------------------------------------------------

def test_product_lifecycle_increments_generation(
    db_session,
    two_tenants,
):
    tenant_a, tenant_b = two_tenants

    assert generation(db_session, tenant_a.id) == 0
    assert generation(db_session, tenant_b.id) == 0

    product = create_product(
        db_session,
        tenant_a.id,
        product_data(),
    )

    assert generation(db_session, tenant_a.id) == 1
    assert generation(db_session, tenant_b.id) == 0

    update_product(
        db_session,
        tenant_a.id,
        product.id,
        {"title": "Updated Product"},
    )

    assert generation(db_session, tenant_a.id) == 2
    assert generation(db_session, tenant_b.id) == 0

    delete_product(
        db_session,
        tenant_a.id,
        product.id,
    )

    assert generation(db_session, tenant_a.id) == 3
    assert generation(db_session, tenant_b.id) == 0


def test_failed_product_creation_rolls_back_generation(
    db_session,
    two_tenants,
    monkeypatch,
):
    tenant_a, _ = two_tenants

    def fail_generation_bump(*args, **kwargs):
        raise RuntimeError("Simulated generation failure")

    monkeypatch.setattr(
        "bamo.catalog.service.bump_recommendation_cache_generation",
        fail_generation_bump,
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated generation failure",
    ):
        create_product(
            db_session,
            tenant_a.id,
            product_data(),
        )

    assert generation(db_session, tenant_a.id) == 0

    stored_product = db_session.scalar(
        select(Product).where(
            Product.tenant_id == tenant_a.id,
            Product.external_id == "PRODUCT-001",
        )
    )

    assert stored_product is None


# --------------------------------------------------
# EVENT GENERATION
# --------------------------------------------------

def test_event_creation_increments_generation(
    db_session,
    two_tenants,
):
    tenant_a, tenant_b = two_tenants

    product = seed_product(db_session, tenant_a.id)
    customer = seed_customer(db_session, tenant_a.id)

    db_session.commit()

    assert generation(db_session, tenant_a.id) == 0

    create_event(
        db_session,
        tenant_a.id,
        {
            "product_id": product.id,
            "customer_id": customer.id,
            "event_type": "view",
            "session_id": "SESSION-001",
            "event_metadata": {
                "source": "product_page",
            },
        },
    )

    assert generation(db_session, tenant_a.id) == 1
    assert generation(db_session, tenant_b.id) == 0


# --------------------------------------------------
# ORDER GENERATION
# --------------------------------------------------

def test_order_creation_increments_generation(
    db_session,
    two_tenants,
):
    tenant_a, tenant_b = two_tenants

    seed_product(db_session, tenant_a.id)
    seed_customer(db_session, tenant_a.id)

    db_session.commit()

    now = datetime.now(timezone.utc)

    order_data = {
        "external_id": "ORDER-001",
        "customer_external_id": "CUSTOMER-001",
        "status": "pending",
        "currency": "USD",
        "subtotal": Decimal("10.00"),
        "discount_total": Decimal("0.00"),
        "tax_total": Decimal("0.00"),
        "shipping_total": Decimal("0.00"),
        "grand_total": Decimal("10.00"),
        "ordered_at": now,
        "paid_at": None,
        "cancelled_at": None,
        "items": [
            {
                "product_external_id": "PRODUCT-001",
                "sku": "SKU-001",
                "quantity": 1,
                "unit_price": Decimal("10.00"),
                "discount_total": Decimal("0.00"),
            },
        ],
    }

    assert generation(db_session, tenant_a.id) == 0

    order = create_order(
        db_session,
        tenant_a.id,
        order_data,
    )

    assert order.external_id == "ORDER-001"
    assert generation(db_session, tenant_a.id) == 1
    assert generation(db_session, tenant_b.id) == 0


# --------------------------------------------------
# CUSTOMER GENERATION
# --------------------------------------------------

def test_customer_activation_change_increments_generation(
    db_session,
    two_tenants,
):
    tenant_a, tenant_b = two_tenants

    customer = seed_customer(db_session, tenant_a.id)
    db_session.commit()

    assert generation(db_session, tenant_a.id) == 0

    update_customer(
        db_session,
        tenant_a.id,
        customer.id,
        {"is_active": False},
    )

    assert generation(db_session, tenant_a.id) == 1
    assert generation(db_session, tenant_b.id) == 0

    update_customer(
        db_session,
        tenant_a.id,
        customer.id,
        {"is_active": True},
    )

    assert generation(db_session, tenant_a.id) == 2


def test_customer_profile_update_does_not_increment_generation(
    db_session,
    two_tenants,
):
    tenant_a, tenant_b = two_tenants

    customer = seed_customer(db_session, tenant_a.id)
    db_session.commit()

    update_customer(
        db_session,
        tenant_a.id,
        customer.id,
        {
            "email": "updated@example.com",
            "display_name": "Updated Customer",
        },
    )

    assert generation(db_session, tenant_a.id) == 0
    assert generation(db_session, tenant_b.id) == 0

    assert customer.email == "updated@example.com"
    assert customer.display_name == "Updated Customer"
