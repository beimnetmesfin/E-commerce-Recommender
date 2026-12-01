
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from bamo.database.models.tenant import Tenant
from bamo.database.session import get_db
from bamo.dependencies import get_current_tenant
from bamo.tenants.schemas import (
    TenantProfileResponse,
    TenantProfileUpdateRequest,
)
from bamo.tenants.service import (
    TenantNotFoundError,
    update_tenant_profile,
)


router = APIRouter(
    prefix="/tenants",
    tags=["Tenant Management"],
)


@router.get(
    "/me",
    response_model=TenantProfileResponse,
)
def get_my_tenant_profile(
    tenant: Tenant = Depends(get_current_tenant),
):
    """Retrieve the authenticated tenant's profile."""

    return tenant


@router.patch(
    "/me",
    response_model=TenantProfileResponse,
)
def update_my_tenant_profile(
    request: TenantProfileUpdateRequest,
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """Update the authenticated tenant's display name."""

    try:
        return update_tenant_profile(
            db=db,
            tenant_id=tenant.id,
            name=request.name,
        )

    except TenantNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Tenant not found.",
        )
