
from decimal import Decimal
from uuid import UUID
from datetime import datetime

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


MAX_PRODUCT_DESCRIPTION_LENGTH = 10_000
MAX_PRODUCT_IMAGE_URL_LENGTH = 2_048


class ProductCreateRequest(BaseModel):
    """Data required to create a product."""

    model_config = ConfigDict(extra="forbid")

    external_id: str = Field(
        min_length=1,
        max_length=150,
    )

    title: str = Field(
        min_length=1,
        max_length=255,
    )

    description: str | None = Field(
        default=None,
        max_length=MAX_PRODUCT_DESCRIPTION_LENGTH,
    )

    category: str | None = Field(
        default=None,
        max_length=100,
    )

    subcategory: str | None = Field(
        default=None,
        max_length=100,
    )

    price: Decimal = Field(
        ge=0,
        max_digits=12,
        decimal_places=2,
    )

    currency: str = Field(
        min_length=3,
        max_length=3,
        pattern=r"^[A-Z]{3}$",
    )

    stock: int = Field(
        default=0,
        ge=0,
    )

    image_url: str | None = Field(
        default=None,
        max_length=MAX_PRODUCT_IMAGE_URL_LENGTH,
    )

    is_active: bool = True

    @field_validator("external_id", "title")
    @classmethod
    def validate_required_text(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("This field cannot be empty.")

        return value

    @field_validator("currency", mode="before")
    @classmethod
    def normalize_currency(cls, value: str) -> str:
        if isinstance(value, str):
            return value.strip().upper()

        return value


class ProductUpdateRequest(BaseModel):
    """Fields that can be updated on an existing product."""

    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(
        default=None,
        min_length=1,
        max_length=255,
    )

    description: str | None = Field(
        default=None,
        max_length=MAX_PRODUCT_DESCRIPTION_LENGTH,
    )

    category: str | None = Field(
        default=None,
        max_length=100,
    )

    subcategory: str | None = Field(
        default=None,
        max_length=100,
    )

    price: Decimal | None = Field(
        default=None,
        ge=0,
        max_digits=12,
        decimal_places=2,
    )

    currency: str | None = Field(
        default=None,
        min_length=3,
        max_length=3,
        pattern=r"^[A-Z]{3}$",
    )

    stock: int | None = Field(
        default=None,
        ge=0,
    )

    image_url: str | None = Field(
        default=None,
        max_length=MAX_PRODUCT_IMAGE_URL_LENGTH,
    )

    is_active: bool | None = None

    @field_validator(
        "title",
        "price",
        "currency",
        "stock",
        "is_active",
        mode="before",
    )
    @classmethod
    def reject_null_required_values(cls, value):
        if value is None:
            raise ValueError("This field cannot be null.")

        return value

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Product title cannot be empty.")

        return value

    @field_validator("currency", mode="before")
    @classmethod
    def normalize_currency(cls, value: str) -> str:
        if isinstance(value, str):
            return value.strip().upper()

        return value

    @model_validator(mode="after")
    def validate_at_least_one_field(self):
        if not self.model_fields_set:
            raise ValueError("At least one field must be provided.")

        return self


class ProductResponse(BaseModel):
    """Product information returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    tenant_id: UUID
    external_id: str
    title: str
    description: str | None
    category: str | None
    subcategory: str | None
    price: Decimal
    currency: str
    stock: int
    image_url: str | None
    is_active: bool
    created_at: datetime
    updated_at: datetime


class ProductListResponse(BaseModel):
    """Paginated product list returned by the API."""

    items: list[ProductResponse]
    total: int = Field(ge=0)
    limit: int = Field(ge=1, le=100)
    offset: int = Field(ge=0)
