
from datetime import datetime
from decimal import Decimal
from uuid import UUID, uuid4

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKeyConstraint,
    Index,
    Integer,
    Numeric,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from bamo.database.base import Base


class OrderItem(Base):
    __tablename__ = "order_items"

    __table_args__ = (
        UniqueConstraint(
            "tenant_id",
            "id",
            name="uq_order_items_tenant_id_id",
        ),
        ForeignKeyConstraint(
            ["tenant_id", "order_id"],
            ["orders.tenant_id", "orders.id"],
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["tenant_id", "product_id"],
            ["products.tenant_id", "products.id"],
            ondelete="RESTRICT",
        ),
        CheckConstraint(
            "quantity > 0",
            name="positive_quantity",
        ),
        CheckConstraint(
            "refunded_quantity >= 0 "
            "AND refunded_quantity <= quantity",
            name="valid_refunded_quantity",
        ),
        CheckConstraint(
            "unit_price >= 0",
            name="non_negative_unit_price",
        ),
        CheckConstraint(
            "discount_total >= 0",
            name="non_negative_discount_total",
        ),
        CheckConstraint(
            "discount_total <= unit_price * quantity",
            name="discount_not_greater_than_line_total",
        ),
        Index(
            "ix_order_items_tenant_order",
            "tenant_id",
            "order_id",
        ),
        Index(
            "ix_order_items_tenant_product",
            "tenant_id",
            "product_id",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        primary_key=True,
        default=uuid4,
    )

    tenant_id: Mapped[UUID] = mapped_column(
        nullable=False,
    )

    order_id: Mapped[UUID] = mapped_column(
        nullable=False,
    )

    product_id: Mapped[UUID] = mapped_column(
        nullable=False,
    )

    external_product_id: Mapped[str] = mapped_column(
        String(150),
        nullable=False,
    )

    product_title: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    sku: Mapped[str | None] = mapped_column(
        String(150),
        nullable=True,
    )

    quantity: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    unit_price: Mapped[Decimal] = mapped_column(
        Numeric(12, 2),
        nullable=False,
    )

    discount_total: Mapped[Decimal] = mapped_column(
        Numeric(12, 2),
        default=Decimal("0.00"),
        server_default="0",
        nullable=False,
    )

    refunded_quantity: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default="0",
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # Link each order item to its parent order.
    order: Mapped["Order"] = relationship(
        back_populates="items",
    )
