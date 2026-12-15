
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from bamo.authentication.api_keys import create_api_key
from bamo.database.models.api_key import APIKey


def revoke_api_key(
    db: Session,
    tenant_id: UUID,
    api_key_id: UUID,
) -> bool:
    """Revoke an API key belonging to a specific tenant."""

    statement = select(APIKey).where(
        APIKey.id == api_key_id,
        APIKey.tenant_id == tenant_id,
    )

    api_key = db.scalar(statement)

    if api_key is None or not api_key.is_active:
        return False

    api_key.is_active = False
    db.commit()

    return True


def list_api_keys(
    db: Session,
    tenant_id: UUID,
) -> list[APIKey]:
    """Return API keys belonging only to the specified tenant."""

    statement = (
        select(APIKey)
        .where(APIKey.tenant_id == tenant_id)
        .order_by(APIKey.created_at.desc())
    )

    return list(db.scalars(statement).all())


def rotate_api_key(
    db: Session,
    tenant_id: UUID,
    api_key_id: UUID,
) -> tuple[APIKey, str] | None:
    """
    Replace an active API key belonging to a specific tenant.

    A row-level database lock serializes concurrent rotations.
    Returns the replacement APIKey record and its raw key.

    Returns None if the old key does not exist, is inactive,
    or belongs to another tenant.
    """

    statement = (
        select(APIKey)
        .where(
            APIKey.id == api_key_id,
            APIKey.tenant_id == tenant_id,
        )
        .with_for_update()
        .execution_options(populate_existing=True)
    )

    old_api_key = db.scalar(statement)

    if old_api_key is None or not old_api_key.is_active:
        return None

    try:
        new_api_key, raw_api_key = create_api_key(
            tenant_id=tenant_id,
            name=old_api_key.name,
            expires_at=old_api_key.expires_at,
        )

        old_api_key.is_active = False

        db.add(new_api_key)
        db.commit()
        db.refresh(new_api_key)

    except Exception:
        db.rollback()
        raise

    return new_api_key, raw_api_key
