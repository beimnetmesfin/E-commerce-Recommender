
from sqlalchemy import select
from sqlalchemy.orm import Session

from bamo.database.models.api_key import APIKey

def add_api_key(
    db: Session,
    api_key: APIKey,
) -> APIKey:
    """Add an API key record to the current transaction."""

    db.add(api_key)
    db.flush()

    return api_key


def get_api_key_by_hash(
    db: Session,
    key_hash: str,
) -> APIKey | None:
    """Find an API key using its SHA-256 hash."""

    statement = select(APIKey).where(
        APIKey.key_hash == key_hash
    )

    return db.scalar(statement)
