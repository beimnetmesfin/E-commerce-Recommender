
from fastapi import APIRouter, Depends

from bamo.database.models.tenant import Tenant
from bamo.dependencies import get_current_tenant


router = APIRouter(
    prefix="/auth",
    tags=["Authentication"],
)


@router.get("/me")
def get_authenticated_tenant(
    tenant: Tenant = Depends(get_current_tenant),
):
    """Return the identity of the authenticated tenant."""

    return {
        "tenant_id": str(tenant.id),
        "tenant_name": tenant.name,
        "tenant_slug": tenant.slug,
        "is_active": tenant.is_active,
    }
