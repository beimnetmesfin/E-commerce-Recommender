import logging
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    status,
)
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from bamo.database.models.product import Product
from bamo.database.models.tenant import Tenant
from bamo.dependencies import (
    get_db,
    require_admin,
)
from bamo.ml.workers.runtime import get_tenant_index_builder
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


logger = logging.getLogger(__name__)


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
    "/tenants/{tenant_id}/index/rebuild",
    status_code=status.HTTP_200_OK,
)
def rebuild_tenant_product_index(
    tenant_id: UUID,
    db: Session = Depends(get_db),
    index_builder=Depends(get_tenant_index_builder),
):
    """
    Completely rebuild the product index for one active tenant.

    The database transaction is committed after a successful build
    to release the transaction-scoped tenant advisory lock.
    """

    tenant = db.scalar(
        select(Tenant).where(Tenant.id == tenant_id)
    )

    if tenant is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Tenant not found.",
        )

    if not tenant.is_active:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot rebuild the index for an inactive tenant.",
        )

    try:
        index_builder.build_tenant_index(
            db=db,
            tenant_id=tenant_id,
        )

        indexed_product_count = db.scalar(
            select(func.count())
            .select_from(Product)
            .where(
                Product.tenant_id == tenant_id,
                Product.is_active.is_(True),
            )
        ) or 0

        # Releases the transaction-scoped advisory lock.
        db.commit()

        logger.info(
            "Admin rebuilt product index for tenant %s. "
            "Indexed product count: %s.",
            tenant_id,
            indexed_product_count,
        )

        return {
            "tenant_id": str(tenant_id),
            "status": "completed",
            "indexed_product_count": indexed_product_count,
        }

    except Exception:
        db.rollback()

        logger.exception(
            "Failed to rebuild product index for tenant %s.",
            tenant_id,
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Tenant index rebuild failed.",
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