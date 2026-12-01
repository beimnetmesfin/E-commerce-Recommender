
from typing import Any
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from bamo.database.models.customer import Customer


# Fields that a tenant is allowed to change.
CUSTOMER_UPDATE_FIELDS = {
    "email",
    "display_name",
    "is_active",
}

# Fields accepted when creating a customer.
CUSTOMER_CREATE_FIELDS = {
    "external_id",
    "email",
    "display_name",
}


def create_customer(
    db: Session,
    tenant_id: UUID,
    customer_data: dict[str, Any],
) -> Customer:
    """Add a customer belonging to a specific tenant."""

    safe_data = {
        key: value
        for key, value in customer_data.items()
        if key in CUSTOMER_CREATE_FIELDS
    }

    customer = Customer(
        tenant_id=tenant_id,
        **safe_data,
    )

    db.add(customer)
    db.flush()

    return customer


def get_customer_by_id(
    db: Session,
    tenant_id: UUID,
    customer_id: UUID,
) -> Customer | None:
    """Find a customer belonging to a specific tenant."""

    statement = select(Customer).where(
        Customer.id == customer_id,
        Customer.tenant_id == tenant_id,
    )

    return db.scalar(statement)


def get_customer_by_external_id(
    db: Session,
    tenant_id: UUID,
    external_id: str,
) -> Customer | None:
    """Find a tenant's customer using its external ID."""

    statement = select(Customer).where(
        Customer.tenant_id == tenant_id,
        Customer.external_id == external_id,
    )

    return db.scalar(statement)


def list_customers(
    db: Session,
    tenant_id: UUID,
    limit: int = 50,
    offset: int = 0,
    is_active: bool | None = None,
) -> list[Customer]:
    """Return customers belonging to a tenant."""

    statement = select(Customer).where(
        Customer.tenant_id == tenant_id,
    )

    if is_active is not None:
        statement = statement.where(
            Customer.is_active == is_active,
        )

    statement = (
        statement
        .order_by(Customer.created_at.desc())
        .limit(limit)
        .offset(offset)
    )

    return list(db.scalars(statement).all())


def update_customer(
    db: Session,
    tenant_id: UUID,
    customer_id: UUID,
    update_data: dict[str, Any],
) -> Customer | None:
    """Update a customer only if it belongs to the tenant."""

    customer = get_customer_by_id(
        db=db,
        tenant_id=tenant_id,
        customer_id=customer_id,
    )

    if customer is None:
        return None

    for field, value in update_data.items():
        if field in CUSTOMER_UPDATE_FIELDS:
            setattr(customer, field, value)

    db.flush()

    return customer


def delete_customer(
    db: Session,
    tenant_id: UUID,
    customer_id: UUID,
) -> bool:
    """Delete a customer only if it belongs to the tenant."""

    customer = get_customer_by_id(
        db=db,
        tenant_id=tenant_id,
        customer_id=customer_id,
    )

    if customer is None:
        return False

    db.delete(customer)
    db.flush()

    return True


def count_customers(
    db: Session,
    tenant_id: UUID,
    is_active: bool | None = None,
) -> int:
    """Count customers belonging to a tenant."""

    statement = (
        select(func.count())
        .select_from(Customer)
        .where(Customer.tenant_id == tenant_id)
    )

    if is_active is not None:
        statement = statement.where(
            Customer.is_active == is_active,
        )

    return db.scalar(statement) or 0
