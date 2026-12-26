
from typing import Any
from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from bamo.caching.generation import (
    bump_recommendation_cache_generation,
)
from bamo.customers.repository import (
    create_customer as repository_create_customer,
    get_customer_by_id,
    get_customer_by_external_id,
    list_customers as repository_list_customers,
    update_customer as repository_update_customer,
    delete_customer as repository_delete_customer,
    count_customers as repository_count_customers,
)
from bamo.database.models.customer import Customer


class CustomerAlreadyExistsError(Exception):
    """Raised when a tenant already has this external customer ID."""


class CustomerNotFoundError(Exception):
    """Raised when a customer does not exist for the tenant."""


def create_customer(
    db: Session,
    tenant_id: UUID,
    customer_data: dict[str, Any],
) -> Customer:
    """Create a customer for a tenant."""

    external_id = customer_data["external_id"]

    existing_customer = get_customer_by_external_id(
        db=db,
        tenant_id=tenant_id,
        external_id=external_id,
    )

    if existing_customer is not None:
        raise CustomerAlreadyExistsError(
            f"Customer '{external_id}' already exists."
        )

    try:
        customer = repository_create_customer(
            db=db,
            tenant_id=tenant_id,
            customer_data=customer_data,
        )

        db.commit()
        db.refresh(customer)

        return customer

    except IntegrityError as exc:
        db.rollback()

        existing_customer = get_customer_by_external_id(
            db=db,
            tenant_id=tenant_id,
            external_id=external_id,
        )

        if existing_customer is not None:
            raise CustomerAlreadyExistsError(
                f"Customer '{external_id}' already exists."
            ) from exc

        raise

    except Exception:
        db.rollback()
        raise


def get_customer(
    db: Session,
    tenant_id: UUID,
    customer_id: UUID,
) -> Customer:
    """Retrieve a tenant-owned customer."""

    customer = get_customer_by_id(
        db=db,
        tenant_id=tenant_id,
        customer_id=customer_id,
    )

    if customer is None:
        raise CustomerNotFoundError("Customer not found.")

    return customer


def list_customers(
    db: Session,
    tenant_id: UUID,
    limit: int = 50,
    offset: int = 0,
    is_active: bool | None = None,
) -> list[Customer]:
    """Retrieve a tenant's customers with pagination."""

    return repository_list_customers(
        db=db,
        tenant_id=tenant_id,
        limit=limit,
        offset=offset,
        is_active=is_active,
    )


def update_customer(
    db: Session,
    tenant_id: UUID,
    customer_id: UUID,
    update_data: dict[str, Any],
) -> Customer:
    """Update a tenant-owned customer."""

    if not update_data:
        raise ValueError("At least one update field is required.")

    try:
        existing_customer = get_customer_by_id(
            db=db,
            tenant_id=tenant_id,
            customer_id=customer_id,
        )

        if existing_customer is None:
            raise CustomerNotFoundError("Customer not found.")

        was_active = existing_customer.is_active

        customer = repository_update_customer(
            db=db,
            tenant_id=tenant_id,
            customer_id=customer_id,
            update_data=update_data,
        )

        if customer is None:
            raise CustomerNotFoundError("Customer not found.")

        if customer.is_active != was_active:
            bump_recommendation_cache_generation(
                db=db,
                tenant_id=tenant_id,
            )

        db.commit()
        db.refresh(customer)

        return customer

    except Exception:
        db.rollback()
        raise


def delete_customer(
    db: Session,
    tenant_id: UUID,
    customer_id: UUID,
) -> None:
    """Delete a tenant-owned customer and invalidate recommendation caches."""

    try:
        deleted = repository_delete_customer(
            db=db,
            tenant_id=tenant_id,
            customer_id=customer_id,
        )

        if not deleted:
            raise CustomerNotFoundError("Customer not found.")

        bump_recommendation_cache_generation(
            db=db,
            tenant_id=tenant_id,
        )

        db.commit()

    except Exception:
        db.rollback()
        raise


def count_customers(
    db: Session,
    tenant_id: UUID,
    is_active: bool | None = None,
) -> int:
    """Count customers owned by a tenant."""

    return repository_count_customers(
        db=db,
        tenant_id=tenant_id,
        is_active=is_active,
    )
