
from datetime import datetime
from decimal import Decimal
from typing import Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


OrderStatus = Literal[
    "pending",
    "paid",
    "fulfilled",
    "cancelled",
    "partially_refunded",
    "refunded",
]


class OrderItemCreateRequest(BaseModel):
    """One product line submitted by an e-commerce platform."""

    model_config = ConfigDict(extra="forbid")

    product_external_id: str = Field(
        min_length=1,
        max_length=150,
    )

    sku: str | None = Field(
        default=None,
        max_length=150,
    )

    quantity: int = Field(
        gt=0,
        le=1000000,
    )

    unit_price: Decimal = Field(
        ge=0,
        max_digits=12,
        decimal_places=2,
    )

    discount_total: Decimal = Field(
        default=Decimal("0.00"),
        ge=0,
        max_digits=12,
        decimal_places=2,
    )

    @field_validator("product_external_id")
    @classmethod
    def validate_product_external_id(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Product external ID cannot be empty.")

        return value

    @field_validator("sku")
    @classmethod
    def normalize_sku(cls, value: str | None) -> str | None:
        if value is None:
            return None

        value = value.strip()

        return value or None

    @model_validator(mode="after")
    def validate_discount(self):
        line_total = self.unit_price * self.quantity

        if self.discount_total > line_total:
            raise ValueError(
                "Item discount cannot exceed its line total."
            )

        return self


class OrderCreateRequest(BaseModel):
    """Complete order submitted by an e-commerce platform."""

    model_config = ConfigDict(extra="forbid")

    external_id: str = Field(
        min_length=1,
        max_length=150,
    )

    customer_external_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=150,
    )

    status: OrderStatus = "pending"

    currency: str = Field(
        min_length=3,
        max_length=3,
        pattern=r"^[A-Z]{3}$",
    )

    subtotal: Decimal = Field(
        ge=0,
        max_digits=12,
        decimal_places=2,
    )

    discount_total: Decimal = Field(
        default=Decimal("0.00"),
        ge=0,
        max_digits=12,
        decimal_places=2,
    )

    tax_total: Decimal = Field(
        default=Decimal("0.00"),
        ge=0,
        max_digits=12,
        decimal_places=2,
    )

    shipping_total: Decimal = Field(
        default=Decimal("0.00"),
        ge=0,
        max_digits=12,
        decimal_places=2,
    )

    grand_total: Decimal = Field(
        ge=0,
        max_digits=12,
        decimal_places=2,
    )

    ordered_at: datetime

    paid_at: datetime | None = None

    cancelled_at: datetime | None = None

    items: list[OrderItemCreateRequest] = Field(
        min_length=1,
        max_length=500,
    )

    @field_validator("external_id", "customer_external_id")
    @classmethod
    def normalize_external_ids(cls, value):
        if value is None:
            return None

        value = value.strip()

        if not value:
            raise ValueError("External ID cannot be empty.")

        return value

    @field_validator("currency", mode="before")
    @classmethod
    def normalize_currency(cls, value):
        if isinstance(value, str):
            return value.strip().upper()

        return value

    @field_validator(
        "ordered_at",
        "paid_at",
        "cancelled_at",
    )
    @classmethod
    def require_timezone_aware_datetime(cls, value):
        if value is not None and (
            value.tzinfo is None or value.utcoffset() is None
        ):
            raise ValueError(
                "Datetime values must include a timezone."
            )

        return value

    @model_validator(mode="after")
    def validate_order_totals_and_status(self):
        calculated_subtotal = sum(
            (
                item.unit_price * item.quantity
                for item in self.items
            ),
            Decimal("0.00"),
        )

        item_discounts = sum(
            (item.discount_total for item in self.items),
            Decimal("0.00"),
        )

        if calculated_subtotal != self.subtotal:
            raise ValueError(
                "Subtotal must equal the sum of item line totals."
            )

        if self.discount_total > self.subtotal:
            raise ValueError(
                "Order discount cannot exceed subtotal."
            )

        if item_discounts > self.discount_total:
            raise ValueError(
                "Total order discount cannot be less than "
                "the sum of item discounts."
            )

        expected_grand_total = (
            self.subtotal
            - self.discount_total
            + self.tax_total
            + self.shipping_total
        )

        if expected_grand_total != self.grand_total:
            raise ValueError(
                "Grand total must equal subtotal minus discounts "
                "plus tax and shipping."
            )

        if self.status in {
            "paid",
            "fulfilled",
            "partially_refunded",
            "refunded",
        } and self.paid_at is None:
            raise ValueError(
                "paid_at is required for paid or refunded orders."
            )

        if self.status == "cancelled" and self.cancelled_at is None:
            raise ValueError(
                "cancelled_at is required for cancelled orders."
            )

        if self.status != "cancelled" and self.cancelled_at is not None:
            raise ValueError(
                "cancelled_at is only valid for cancelled orders."
            )

        return self


class OrderItemResponse(BaseModel):
    """Historical product information stored in an order."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    tenant_id: UUID
    order_id: UUID
    product_id: UUID
    external_product_id: str
    product_title: str
    sku: str | None
    quantity: int
    unit_price: Decimal
    discount_total: Decimal
    refunded_quantity: int
    created_at: datetime


class OrderResponse(BaseModel):
    """Order information returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    tenant_id: UUID
    external_id: str
    customer_id: UUID | None
    status: str
    currency: str
    subtotal: Decimal
    discount_total: Decimal
    tax_total: Decimal
    shipping_total: Decimal
    grand_total: Decimal
    ordered_at: datetime
    paid_at: datetime | None
    cancelled_at: datetime | None
    created_at: datetime
    updated_at: datetime
    items: list[OrderItemResponse] = []


class OrderListResponse(BaseModel):
    """Paginated orders returned by the API."""

    items: list[OrderResponse]
    total: int = Field(ge=0)
    limit: int = Field(ge=1, le=100)
    offset: int = Field(ge=0)
