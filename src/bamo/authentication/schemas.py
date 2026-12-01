
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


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
        description="Optional expiration date and time.",
    )
