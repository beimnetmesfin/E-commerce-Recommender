from datetime import datetime, timezone
from uuid import UUID

from bamo.core.security import (
    generate_api_key,
    get_api_key_prefix,
    hash_api_key,
)
from bamo.database.models.api_key import APIKey


def validate_api_key_expiration(
    expires_at: datetime | None,
) -> None:
    """Reject expiration dates that are naive or not in the future."""

    if expires_at is None:
        return

    if expires_at.utcoffset() is None:
        raise ValueError(
            "Expiration date must include a timezone."
        )

    if expires_at <= datetime.now(timezone.utc):
        raise ValueError(
            "Expiration date must be in the future."
        )


def create_api_key(
    tenant_id: UUID,
    name: str,
    expires_at: datetime | None = None,
) -> tuple[APIKey, str]:
    """
    Create a valid API key record and return the raw key once.

    The returned APIKey object contains only the hash,
    never the original credential.
    """

    validate_api_key_expiration(expires_at)

    raw_key = generate_api_key()

    api_key_record = APIKey(
        tenant_id=tenant_id,
        name=name,
        key_prefix=get_api_key_prefix(raw_key),
        key_hash=hash_api_key(raw_key),
        expires_at=expires_at,
    )

    return api_key_record, raw_key
