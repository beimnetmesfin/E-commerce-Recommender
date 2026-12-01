
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    status,
)
from sqlalchemy.orm import Session

from bamo.dependencies import (
    get_db,
    require_admin,
)
from bamo.tenants.schemas import (
    TenantProvisionRequest,
    TenantProvisionResponse,
    TenantProfileResponse,
)
from bamo.tenants.service import (
    TenantAlreadyExistsError,
    TenantNotFoundError,
    provision_tenant,
    get_tenant,
    list_tenants,
    suspend_tenant,
    reactivate_tenant,
)


router = APIRouter(
    prefix="/admin",
    tags=["Platform Administration"],
    dependencies=[Depends(require_admin)],
)


@router.get("/me")
def get_admin_identity():
    """Verify platform administrator access."""

    return {
        "authenticated": True,
        "role": "platform_admin",
        "service": "BAMO",
    }


@router.post(
    "/tenants",
    response_model=TenantProvisionResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_tenant_for_customer(
    request: TenantProvisionRequest,
    db: Session = Depends(get_db),
):
    """Provision a tenant and generate its first API key."""

    try:
        tenant, raw_api_key = provision_tenant(
            db=db,
            name=request.name,
            slug=request.slug,
            api_key_name=request.api_key_name,
            expires_at=request.expires_at,
        )

        return TenantProvisionResponse(
            id=tenant.id,
            name=tenant.name,
            slug=tenant.slug,
            is_active=tenant.is_active,
            created_at=tenant.created_at,
            api_key=raw_api_key,
        )

    except TenantAlreadyExistsError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A tenant with this slug already exists.",
        )


@router.get(
    "/tenants",
    response_model=list[TenantProfileResponse],
)
def get_all_tenants(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    """List registered tenants."""

    return list_tenants(
        db=db,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/tenants/{tenant_id}",
    response_model=TenantProfileResponse,
)
def get_tenant_details(
    tenant_id: UUID,
    db: Session = Depends(get_db),
):
    """Inspect an individual tenant."""

    try:
        return get_tenant(
            db=db,
            tenant_id=tenant_id,
        )

    except TenantNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Tenant not found.",
        )


@router.post(
    "/tenants/{tenant_id}/suspend",
    response_model=TenantProfileResponse,
)
def suspend_customer_tenant(
    tenant_id: UUID,
    db: Session = Depends(get_db),
):
    """Suspend a tenant and block its API key authentication."""

    try:
        return suspend_tenant(
            db=db,
            tenant_id=tenant_id,
        )

    except TenantNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Tenant not found.",
        )


@router.post(
    "/tenants/{tenant_id}/reactivate",
    response_model=TenantProfileResponse,
)
def reactivate_customer_tenant(
    tenant_id: UUID,
    db: Session = Depends(get_db),
):
    """Reactivate a previously suspended tenant."""

    try:
        return reactivate_tenant(
            db=db,
            tenant_id=tenant_id,
        )

    except TenantNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Tenant not found.",
        )
