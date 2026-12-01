
from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    JSON,
    String,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from bamo.database.base import Base


class Event(Base):
    __tablename__ = "events"

    __table_args__ = (
        CheckConstraint(
            "event_type IN ('view', 'click', 'like', 'add_to_cart', 'purchase')",
            name="valid_event_type",
        ),
        ForeignKeyConstraint(
            ["tenant_id", "product_id"],
            ["products.tenant_id", "products.id"],
            name="fk_events_tenant_product",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["tenant_id", "customer_id"],
            ["customers.tenant_id", "customers.id"],
            name="fk_events_tenant_customer",
            ondelete="RESTRICT",
        ),
        Index(
            "ix_events_tenant_customer_occurred",
            "tenant_id",
            "customer_id",
            "occurred_at",
        ),
        Index(
            "ix_events_tenant_product_occurred",
            "tenant_id",
            "product_id",
            "occurred_at",
        ),
        Index(
            "ix_events_tenant_type_occurred",
            "tenant_id",
            "event_type",
            "occurred_at",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        primary_key=True,
        default=uuid4,
    )

    tenant_id: Mapped[UUID] = mapped_column(
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
    )

    customer_id: Mapped[UUID | None] = mapped_column(
        nullable=True,
    )

    product_id: Mapped[UUID] = mapped_column(
        nullable=False,
    )

    event_type: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
    )

    session_id: Mapped[str | None] = mapped_column(
        String(150),
        nullable=True,
    )

    event_metadata: Mapped[dict[str, Any]] = mapped_column(
        JSON,
        default=dict,
        nullable=False,
    )

    occurred_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
