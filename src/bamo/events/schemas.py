import json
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

MAX_EVENT_METADATA_BYTES = 16 * 1024
MAX_EVENT_METADATA_DEPTH = 8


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

    @field_validator("occurred_at")
    @classmethod
    def require_timezone_aware_datetime(
        cls,
        value: datetime | None,
    ) -> datetime | None:
        if value is not None and (
            value.tzinfo is None or value.utcoffset() is None
        ):
            raise ValueError(
                "Datetime values must include a timezone."
            )

        return value

    @field_validator("event_metadata")
    @classmethod
    def validate_event_metadata(
        cls,
        value: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            serialized = json.dumps(
                value,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )
        except (TypeError, ValueError, OverflowError, RecursionError) as error:
            raise ValueError(
                "Event metadata must contain valid JSON values."
            ) from error

        metadata_size = len(serialized.encode("utf-8"))

        if metadata_size > MAX_EVENT_METADATA_BYTES:
            raise ValueError(
                "Event metadata exceeds the maximum size of 16 KiB."
            )

        containers = [(value, 1)]

        while containers:
            current, depth = containers.pop()

            if depth > MAX_EVENT_METADATA_DEPTH:
                raise ValueError(
                    "Event metadata exceeds the maximum nesting depth."
                )

            if isinstance(current, dict):
                children = current.values()
            elif isinstance(current, list):
                children = current
            else:
                continue

            for child in children:
                if isinstance(child, (dict, list)):
                    containers.append((child, depth + 1))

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
