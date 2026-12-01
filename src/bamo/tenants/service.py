
from datetime import datetime
from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from bamo.authentication.api_keys import create_api_key
from bamo.authentication.repository import add_api_key
from bamo.database.models.tenant import Tenant
from bamo.tenants.repository import (
    create_tenant,
    get_tenant_by_slug,
    get_tenant_by_id,
    list_tenants as repository_list_tenants,
    update_tenant_name,
    set_tenant_active_status,
)


class TenantAlreadyExistsError(Exception):
    """Raised when a tenant slug is already registered."""


class TenantNotFoundError(Exception):
    """Raised when a tenant cannot be found."""


def provision_tenant(
    db: Session,
    name: str,
    slug: str,
    api_key_name: str = "Default API Key",
    expires_at: datetime | None = None,
) -> tuple[Tenant, str]:
    """
    Create a tenant and its first API key atomically.

    Returns the tenant and raw API key.
    The raw API key must only be displayed once.
    """

    try:
        existing_tenant = get_tenant_by_slug(
            db=db,
            slug=slug,
        )

        if existing_tenant is not None:
            raise TenantAlreadyExistsError(
                f"Tenant slug '{slug}' already exists."
            )

        tenant = create_tenant(
            db=db,
            name=name,
            slug=slug,
        )

        api_key_record, raw_api_key = create_api_key(
            tenant_id=tenant.id,
            name=api_key_name,
            expires_at=expires_at,
        )

        add_api_key(
            db=db,
            api_key=api_key_record,
        )

        db.commit()
        db.refresh(tenant)

        return tenant, raw_api_key

    except IntegrityError as exc:
        db.rollback()

        raise TenantAlreadyExistsError(
            f"Tenant slug '{slug}' already exists."
        ) from exc

    except Exception:
        db.rollback()
        raise


def get_tenant(
    db: Session,
    tenant_id: UUID,
) -> Tenant:
    """Retrieve one tenant or raise an error."""

    tenant = get_tenant_by_id(
        db=db,
        tenant_id=tenant_id,
    )

    if tenant is None:
        raise TenantNotFoundError(
            "Tenant not found."
        )

    return tenant


def list_tenants(
    db: Session,
    limit: int = 50,
    offset: int = 0,
) -> list[Tenant]:
    """Retrieve a paginated list of tenants."""

    return repository_list_tenants(
        db=db,
        limit=limit,
        offset=offset,
    )


def suspend_tenant(
    db: Session,
    tenant_id: UUID,
) -> Tenant:
    """Deactivate a tenant."""

    return update_tenant_status(
        db=db,
        tenant_id=tenant_id,
        is_active=False,
    )


def reactivate_tenant(
    db: Session,
    tenant_id: UUID,
) -> Tenant:
    """Reactivate a tenant."""

    return update_tenant_status(
        db=db,
        tenant_id=tenant_id,
        is_active=True,
    )


def update_tenant_status(
    db: Session,
    tenant_id: UUID,
    is_active: bool,
) -> Tenant:
    """Update tenant activation status transactionally."""

    try:
        tenant = set_tenant_active_status(
            db=db,
            tenant_id=tenant_id,
            is_active=is_active,
        )

        if tenant is None:
            raise TenantNotFoundError(
                "Tenant not found."
            )

        db.commit()
        db.refresh(tenant)

        return tenant

    except Exception:
        db.rollback()
        raise


def update_tenant_profile(
    db: Session,
    tenant_id: UUID,
    name: str,
) -> Tenant:
    """Update a tenant profile safely."""

    try:
        tenant = update_tenant_name(
            db=db,
            tenant_id=tenant_id,
            name=name,
        )

        if tenant is None:
            raise TenantNotFoundError(
                "Tenant not found."
            )

        db.commit()
        db.refresh(tenant)

        return tenant

    except Exception:
        db.rollback()
        raise
