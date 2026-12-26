
from datetime import datetime, timezone
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


class TenantProvisionRequest(BaseModel):
    """Data required to provision a new tenant."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        min_length=1,
        max_length=150,
    )

    slug: str = Field(
        min_length=3,
        max_length=100,
        pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$",
    )

    api_key_name: str = Field(
        default="Default API Key",
        min_length=1,
        max_length=100,
    )

    expires_at: datetime | None = None

    @field_validator("name", "api_key_name")
    @classmethod
    def validate_nonempty_text(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("This field cannot be empty.")

        return value

    @field_validator("slug", mode="before")
    @classmethod
    def normalize_slug(cls, value: str) -> str:
        if isinstance(value, str):
            return value.strip().lower()

        return value

    @field_validator("expires_at")
    @classmethod
    def validate_expires_at(
        cls,
        value: datetime | None,
    ) -> datetime | None:
        """Require an explicitly timezone-aware future expiration."""

        if value is None:
            return None

        if value.utcoffset() is None:
            raise ValueError(
                "Expiration date must include a timezone."
            )

        if value <= datetime.now(timezone.utc):
            raise ValueError(
                "Expiration date must be in the future."
            )

        return value


class TenantProvisionResponse(BaseModel):
    """Tenant details and its newly generated API key."""

    id: UUID
    name: str
    slug: str
    is_active: bool
    created_at: datetime
    api_key: str


class TenantProfileUpdateRequest(BaseModel):
    """Fields a tenant can update in its own profile."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        min_length=1,
        max_length=150,
        description="The tenant's display name.",
    )

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Tenant name cannot be empty.")

        return value


class TenantProfileResponse(BaseModel):
    """Public profile information for a tenant."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    slug: str
    is_active: bool
    created_at: datetime