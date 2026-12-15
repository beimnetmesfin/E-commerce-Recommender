
from datetime import datetime, timezone

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


class APIKeyCreateRequest(BaseModel):
    """Data required to create a new API key."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        min_length=1,
        max_length=100,
        description="A descriptive name for the API key.",
    )

    expires_at: datetime | None = Field(
        default=None,
        description="Optional timezone-aware expiration date and time.",
    )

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
