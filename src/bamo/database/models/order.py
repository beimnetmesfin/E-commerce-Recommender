
from datetime import datetime
from decimal import Decimal
from uuid import UUID, uuid4

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKeyConstraint,
    Index,
    Numeric,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from bamo.database.base import Base
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bamo.database.models.order_item import OrderItem
class Order(Base):
    __tablename__ = "orders"

    __table_args__ = (
        UniqueConstraint(
            "tenant_id",
            "external_id",
            name="uq_orders_tenant_external_id",
        ),
        UniqueConstraint(
            "tenant_id",
            "id",
            name="uq_orders_tenant_id_id",
        ),
        ForeignKeyConstraint(
            ["tenant_id"],
            ["tenants.id"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["tenant_id", "customer_id"],
            ["customers.tenant_id", "customers.id"],
            ondelete="RESTRICT",
        ),
        CheckConstraint(
            "status IN "
            "('pending', 'paid', 'fulfilled', 'cancelled', "
            "'partially_refunded', 'refunded')",
            name="valid_status",
        ),
        CheckConstraint(
            "subtotal >= 0",
            name="non_negative_subtotal",
        ),
        CheckConstraint(
            "discount_total >= 0",
            name="non_negative_discount_total",
        ),
        CheckConstraint(
            "discount_total <= subtotal",
            name="discount_not_greater_than_subtotal",
        ),
        CheckConstraint(
            "tax_total >= 0",
            name="non_negative_tax_total",
        ),
        CheckConstraint(
            "shipping_total >= 0",
            name="non_negative_shipping_total",
        ),
        CheckConstraint(
            "grand_total >= 0",
            name="non_negative_grand_total",
        ),
        CheckConstraint(
            "grand_total = "
            "subtotal - discount_total + tax_total + shipping_total",
            name="grand_total_matches_components",
        ),
        Index(
            "ix_orders_tenant_ordered_at",
            "tenant_id",
            "ordered_at",
        ),
        Index(
            "ix_orders_tenant_status_ordered",
            "tenant_id",
            "status",
            "ordered_at",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        primary_key=True,
        default=uuid4,
    )

    tenant_id: Mapped[UUID] = mapped_column(
        nullable=False,
    )

    external_id: Mapped[str] = mapped_column(
        String(150),
        nullable=False,
    )

    customer_id: Mapped[UUID | None] = mapped_column(
        nullable=True,
    )

    status: Mapped[str] = mapped_column(
        String(30),
        default="pending",
        server_default="pending",
        nullable=False,
    )

    currency: Mapped[str] = mapped_column(
        String(3),
        nullable=False,
    )

    subtotal: Mapped[Decimal] = mapped_column(
        Numeric(12, 2),
        nullable=False,
    )

    discount_total: Mapped[Decimal] = mapped_column(
        Numeric(12, 2),
        default=Decimal("0.00"),
        server_default="0",
        nullable=False,
    )

    tax_total: Mapped[Decimal] = mapped_column(
        Numeric(12, 2),
        default=Decimal("0.00"),
        server_default="0",
        nullable=False,
    )

    shipping_total: Mapped[Decimal] = mapped_column(
        Numeric(12, 2),
        default=Decimal("0.00"),
        server_default="0",
        nullable=False,
    )

    grand_total: Mapped[Decimal] = mapped_column(
        Numeric(12, 2),
        nullable=False,
    )

    ordered_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    paid_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    cancelled_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    # Relationship to the historical line items in this order.
    # No delete cascade: order history must not be deleted accidentally.
    items: Mapped[list["OrderItem"]] = relationship(
        back_populates="order",
        cascade="save-update, merge",
        passive_deletes=True,
    )
