
from datetime import datetime
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


class CustomerCreateRequest(BaseModel):
    """Data required to create a customer."""

    model_config = ConfigDict(extra="forbid")

    external_id: str = Field(
        min_length=1,
        max_length=150,
    )

    email: str | None = Field(
        default=None,
        max_length=320,
    )

    display_name: str | None = Field(
        default=None,
        max_length=255,
    )

    @field_validator("external_id")
    @classmethod
    def validate_external_id(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("External ID cannot be empty.")

        return value

    @field_validator("email", "display_name")
    @classmethod
    def normalize_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None

        value = value.strip()

        return value or None


class CustomerUpdateRequest(BaseModel):
    """Fields that can be updated on an existing customer."""

    model_config = ConfigDict(extra="forbid")

    email: str | None = Field(
        default=None,
        max_length=320,
    )

    display_name: str | None = Field(
        default=None,
        max_length=255,
    )

    is_active: bool | None = None

    @field_validator("is_active", mode="before")
    @classmethod
    def reject_null_is_active(cls, value):
        if value is None:
            raise ValueError("is_active cannot be null.")

        return value

    @field_validator("email", "display_name")
    @classmethod
    def normalize_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None

        value = value.strip()

        return value or None

    @model_validator(mode="after")
    def validate_at_least_one_field(self):
        if not self.model_fields_set:
            raise ValueError("At least one field must be provided.")

        return self


class CustomerResponse(BaseModel):
    """Customer information returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    tenant_id: UUID
    external_id: str
    email: str | None
    display_name: str | None
    is_active: bool
    created_at: datetime
    updated_at: datetime


class CustomerListResponse(BaseModel):
    """Paginated customer list returned by the API."""

    items: list[CustomerResponse]
    total: int = Field(ge=0)
    limit: int = Field(ge=1, le=100)
    offset: int = Field(ge=0)
