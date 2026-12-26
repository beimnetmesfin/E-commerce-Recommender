
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    Response,
    status,
)
from sqlalchemy.orm import Session

from bamo.database.session import get_db
from bamo.database.models.tenant import Tenant
from bamo.dependencies import get_current_tenant

from bamo.catalog.schemas import (
    ProductCreateRequest,
    ProductUpdateRequest,
    ProductResponse,
    ProductListResponse,
)

from bamo.catalog.service import (
    create_product,
    get_product,
    list_products,
    update_product,
    delete_product,
    count_products,
    ProductAlreadyExistsError,
    ProductNotFoundError,
    ProductHasEventsError,
    TenantQuotaExceededError,
)


router = APIRouter(
    prefix="/products",
    tags=["Product Catalog"],
)


@router.post(
    "/",
    response_model=ProductResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_product_endpoint(
    request: ProductCreateRequest,
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """Create a product for the authenticated tenant."""

    try:
        return create_product(
            db=db,
            tenant_id=tenant.id,
            product_data=request.model_dump(),
        )

    except ProductAlreadyExistsError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A product with this external ID already exists.",
        )

    except TenantQuotaExceededError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc


@router.get(
    "/",
    response_model=ProductListResponse,
)
def list_products_endpoint(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    category: str | None = Query(default=None),
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """List products belonging to the authenticated tenant."""

    products = list_products(
        db=db,
        tenant_id=tenant.id,
        limit=limit,
        offset=offset,
        category=category,
    )

    total = count_products(
        db=db,
        tenant_id=tenant.id,
    )

    return ProductListResponse(
        items=products,
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{product_id}",
    response_model=ProductResponse,
)
def get_product_endpoint(
    product_id: UUID,
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """Retrieve one product belonging to the authenticated tenant."""

    try:
        return get_product(
            db=db,
            tenant_id=tenant.id,
            product_id=product_id,
        )

    except ProductNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Product not found.",
        )


@router.patch(
    "/{product_id}",
    response_model=ProductResponse,
)
def update_product_endpoint(
    product_id: UUID,
    request: ProductUpdateRequest,
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """Update a product belonging to the authenticated tenant."""

    try:
        return update_product(
            db=db,
            tenant_id=tenant.id,
            product_id=product_id,
            update_data=request.model_dump(exclude_unset=True),
        )

    except ProductNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Product not found.",
        )


@router.delete(
    "/{product_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_product_endpoint(
    product_id: UUID,
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """Delete a product only when it has no recorded events."""

    try:
        delete_product(
            db=db,
            tenant_id=tenant.id,
            product_id=product_id,
        )

    except ProductNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Product not found.",
        )

    except ProductHasEventsError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "This product has recorded events and cannot be deleted. "
                "Deactivate it instead."
            ),
        )

    return Response(status_code=status.HTTP_204_NO_CONTENT)
