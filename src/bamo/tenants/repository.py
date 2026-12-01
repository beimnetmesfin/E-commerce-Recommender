
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from bamo.database.models.tenant import Tenant


def create_tenant(
    db: Session,
    name: str,
    slug: str,
) -> Tenant:
    """Add a tenant to the current database transaction."""

    tenant = Tenant(
        name=name,
        slug=slug,
    )

    db.add(tenant)
    db.flush()

    return tenant


def get_tenant_by_slug(
    db: Session,
    slug: str,
) -> Tenant | None:
    """Find a tenant using its unique slug."""

    statement = select(Tenant).where(
        Tenant.slug == slug
    )

    return db.scalar(statement)


def get_tenant_by_id(
    db: Session,
    tenant_id: UUID,
) -> Tenant | None:
    """Find a tenant using its UUID."""

    statement = select(Tenant).where(
        Tenant.id == tenant_id
    )

    return db.scalar(statement)


def list_tenants(
    db: Session,
    limit: int = 50,
    offset: int = 0,
) -> list[Tenant]:
    """Return tenants using pagination."""

    statement = (
        select(Tenant)
        .order_by(Tenant.created_at.desc())
        .limit(limit)
        .offset(offset)
    )

    return list(db.scalars(statement).all())


def update_tenant_name(
    db: Session,
    tenant_id: UUID,
    name: str,
) -> Tenant | None:
    """Update a tenant's display name."""

    tenant = get_tenant_by_id(
        db=db,
        tenant_id=tenant_id,
    )

    if tenant is None:
        return None

    tenant.name = name

    db.flush()

    return tenant


def set_tenant_active_status(
    db: Session,
    tenant_id: UUID,
    is_active: bool,
) -> Tenant | None:
    """Change a tenant's activation status."""

    tenant = get_tenant_by_id(
        db=db,
        tenant_id=tenant_id,
    )

    if tenant is None:
        return None

    tenant.is_active = is_active

    db.flush()

    return tenant
