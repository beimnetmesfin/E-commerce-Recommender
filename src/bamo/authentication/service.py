from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from bamo.core.security import hash_api_key
from bamo.database.models.tenant import Tenant
from bamo.authentication.repository import get_api_key_by_hash


class AuthenticationError(Exception):
    """Raised when API key authentication fails."""


def authenticate_api_key(
    db: Session,
    raw_api_key: str,
) -> Tenant:

    if not raw_api_key:
        raise AuthenticationError("Invalid API key.")

    key_hash = hash_api_key(raw_api_key)

    api_key = get_api_key_by_hash(
        db=db,
        key_hash=key_hash,
    )

    if api_key is None:
        raise AuthenticationError("Invalid API key.")

    if not api_key.is_active:
        raise AuthenticationError("Invalid API key.")

    now = datetime.now(timezone.utc)

    if api_key.expires_at is not None:
        expires_at = api_key.expires_at

        # SQLite may return naive datetimes even when the SQLAlchemy
        # column is configured with timezone=True. BAMO stores these
        # timestamps in UTC, so interpret naive values as UTC.
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)

        if expires_at <= now:
            raise AuthenticationError("Invalid API key.")

    tenant = db.scalar(
        select(Tenant).where(
            Tenant.id == api_key.tenant_id
        )
    )

    if tenant is None or not tenant.is_active:
        raise AuthenticationError("Invalid API key.")

    # Only successfully authenticated API keys update this field.
    api_key.last_used_at = now

    return tenant
