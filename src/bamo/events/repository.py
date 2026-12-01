
from typing import Any
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from bamo.database.models.customer import Customer
from bamo.database.models.event import Event
from bamo.database.models.product import Product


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


def get_product_by_id(
    db: Session,
    tenant_id: UUID,
    product_id: UUID,
) -> Product | None:
    """Find a product belonging to a specific tenant."""

    statement = select(Product).where(
        Product.id == product_id,
        Product.tenant_id == tenant_id,
    )

    return db.scalar(statement)


def create_event(
    db: Session,
    tenant_id: UUID,
    event_data: dict[str, Any],
) -> Event:
    """Create an event belonging to a specific tenant."""

    allowed_fields = {
        "customer_id",
        "product_id",
        "event_type",
        "session_id",
        "event_metadata",
        "occurred_at",
    }

    safe_data = {
        key: value
        for key, value in event_data.items()
        if key in allowed_fields and value is not None
    }

    event = Event(
        tenant_id=tenant_id,
        **safe_data,
    )

    db.add(event)
    db.flush()

    return event


def get_event_by_id(
    db: Session,
    tenant_id: UUID,
    event_id: UUID,
) -> Event | None:
    """Find an event belonging to a specific tenant."""

    statement = select(Event).where(
        Event.id == event_id,
        Event.tenant_id == tenant_id,
    )

    return db.scalar(statement)


def list_events(
    db: Session,
    tenant_id: UUID,
    limit: int = 50,
    offset: int = 0,
    customer_id: UUID | None = None,
    product_id: UUID | None = None,
    event_type: str | None = None,
) -> list[Event]:
    """Return events belonging to a tenant with optional filters."""

    statement = select(Event).where(
        Event.tenant_id == tenant_id,
    )

    if customer_id is not None:
        statement = statement.where(
            Event.customer_id == customer_id,
        )

    if product_id is not None:
        statement = statement.where(
            Event.product_id == product_id,
        )

    if event_type is not None:
        statement = statement.where(
            Event.event_type == event_type,
        )

    statement = (
        statement
        .order_by(Event.occurred_at.desc())
        .limit(limit)
        .offset(offset)
    )

    return list(db.scalars(statement).all())


def count_events(
    db: Session,
    tenant_id: UUID,
    customer_id: UUID | None = None,
    product_id: UUID | None = None,
    event_type: str | None = None,
) -> int:
    """Count events belonging to a tenant with optional filters."""

    statement = (
        select(func.count())
        .select_from(Event)
        .where(Event.tenant_id == tenant_id)
    )

    if customer_id is not None:
        statement = statement.where(
            Event.customer_id == customer_id,
        )

    if product_id is not None:
        statement = statement.where(
            Event.product_id == product_id,
        )

    if event_type is not None:
        statement = statement.where(
            Event.event_type == event_type,
        )

    return db.scalar(statement) or 0
