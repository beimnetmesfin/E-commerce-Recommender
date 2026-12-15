import logging
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    Request,
    status,
)
from bamo.ml.workers.safe_logging import log_safe_exception
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from bamo.authentication.api_keys import (
    create_api_key as build_api_key,
)
from bamo.authentication.schemas import APIKeyCreateRequest
from bamo.config import get_settings
from bamo.database.models.api_key import APIKey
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


@router.post(
    "/tenants/{tenant_id}/api-keys",
    status_code=status.HTTP_201_CREATED,
)
def create_api_key_for_existing_tenant(
    tenant_id: UUID,
    request: APIKeyCreateRequest,
    db: Session = Depends(get_db),
):
    """
    Create a new API key for an existing active tenant.

    The raw API key is returned only once.
    Only its secure hash is stored in the database.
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
            detail="Cannot create an API key for an inactive tenant.",
        )

    api_key_record, raw_api_key = build_api_key(
        tenant_id=tenant.id,
        name=request.name,
        expires_at=request.expires_at,
    )

    try:
        db.add(api_key_record)
        db.commit()
        db.refresh(api_key_record)

    except Exception:
        db.rollback()
        raise

    logger.info(
        "Created API key record %s for tenant %s.",
        api_key_record.id,
        tenant.id,
    )

    return {
        "message": "API key created successfully.",
        "tenant_id": str(tenant.id),
        "tenant_name": tenant.name,
        "api_key": raw_api_key,
        "id": str(api_key_record.id),
        "name": api_key_record.name,
        "key_prefix": api_key_record.key_prefix,
        "created_at": api_key_record.created_at,
        "expires_at": api_key_record.expires_at,
    }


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

    except Exception as error:
        db.rollback()

        log_safe_exception(
            logger,
            logging.ERROR,
            "Failed to rebuild product index for tenant %s.",
            tenant_id,
            error=error,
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


@router.get("/metrics")
def get_platform_metrics(request: Request):
    """
    Return process-local recommendation cache metrics.

    This route inherits platform administrator authentication.
    """

    metrics = getattr(
        request.app.state,
        "cache_metrics",
        None,
    )

    if metrics is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Cache metrics are not initialized.",
        )

    redis_manager = getattr(
        request.app.state,
        "redis_manager",
        None,
    )

    settings = get_settings()

    return {
        "cache": metrics.snapshot(),
        "redis": {
            "enabled": settings.redis_enabled,
            "connected": (
                redis_manager.available
                if redis_manager is not None
                else False
            ),
        },
        "scope": "single_api_worker",
    }
