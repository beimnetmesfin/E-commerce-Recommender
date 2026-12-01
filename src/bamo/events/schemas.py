
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


EventType = Literal[
    "view",
    "click",
    "like",
    "add_to_cart",
    "purchase",
]


class EventCreateRequest(BaseModel):
    """Data required to record a customer interaction."""

    model_config = ConfigDict(extra="forbid")

    customer_id: UUID | None = None
    product_id: UUID

    event_type: EventType

    session_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=150,
    )

    event_metadata: dict[str, Any] = Field(
        default_factory=dict,
    )

    occurred_at: datetime | None = None

    @field_validator("session_id")
    @classmethod
    def normalize_session_id(cls, value: str | None) -> str | None:
        if value is None:
            return None

        value = value.strip()

        if not value:
            raise ValueError("Session ID cannot be empty.")

        return value


class EventResponse(BaseModel):
    """Event information returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    tenant_id: UUID
    customer_id: UUID | None
    product_id: UUID
    event_type: str
    session_id: str | None
    event_metadata: dict[str, Any]
    occurred_at: datetime
    created_at: datetime


class EventListResponse(BaseModel):
    """Paginated list of recorded events."""

    items: list[EventResponse]
    total: int = Field(ge=0)
    limit: int = Field(ge=1, le=100)
    offset: int = Field(ge=0)
