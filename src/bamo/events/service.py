from typing import Any
from uuid import UUID

from sqlalchemy.orm import Session

from bamo.caching.generation import (
    bump_recommendation_cache_generation,
)
from bamo.database.models.event import Event
from bamo.events.repository import (
    create_event as repository_create_event,
    get_customer_by_id,
    get_product_by_id,
    get_event_by_id,
    list_events as repository_list_events,
    count_events as repository_count_events,
)


class CustomerNotFoundError(Exception):
    """Raised when a customer does not belong to the tenant."""


class ProductNotFoundError(Exception):
    """Raised when a product does not belong to the tenant."""


class EventNotFoundError(Exception):
    """Raised when an event does not belong to the tenant."""


def create_event(
    db: Session,
    tenant_id: UUID,
    event_data: dict[str, Any],
) -> Event:
    """Create an event after validating tenant ownership."""

    product_id = event_data["product_id"]
    customer_id = event_data.get("customer_id")

    try:
        product = get_product_by_id(
            db=db,
            tenant_id=tenant_id,
            product_id=product_id,
        )

        if product is None:
            raise ProductNotFoundError("Product not found.")

        if customer_id is not None:
            customer = get_customer_by_id(
                db=db,
                tenant_id=tenant_id,
                customer_id=customer_id,
            )

            if customer is None:
                raise CustomerNotFoundError("Customer not found.")

        event = repository_create_event(
            db=db,
            tenant_id=tenant_id,
            event_data=event_data,
        )

        bump_recommendation_cache_generation(
            db=db,
            tenant_id=tenant_id,
        )

        db.commit()
        db.refresh(event)

        return event

    except Exception:
        db.rollback()
        raise


def get_event(
    db: Session,
    tenant_id: UUID,
    event_id: UUID,
) -> Event:
    """Retrieve an event belonging to a tenant."""

    event = get_event_by_id(
        db=db,
        tenant_id=tenant_id,
        event_id=event_id,
    )

    if event is None:
        raise EventNotFoundError("Event not found.")

    return event


def list_events(
    db: Session,
    tenant_id: UUID,
    limit: int = 50,
    offset: int = 0,
    customer_id: UUID | None = None,
    product_id: UUID | None = None,
    event_type: str | None = None,
) -> list[Event]:
    """Retrieve a tenant's events with optional filters."""

    return repository_list_events(
        db=db,
        tenant_id=tenant_id,
        limit=limit,
        offset=offset,
        customer_id=customer_id,
        product_id=product_id,
        event_type=event_type,
    )


def count_events(
    db: Session,
    tenant_id: UUID,
    customer_id: UUID | None = None,
    product_id: UUID | None = None,
    event_type: str | None = None,
) -> int:
    """Count events belonging to a tenant."""

    return repository_count_events(
        db=db,
        tenant_id=tenant_id,
        customer_id=customer_id,
        product_id=product_id,
        event_type=event_type,
    )