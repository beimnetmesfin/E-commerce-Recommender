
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

from bamo.customers.schemas import (
    CustomerCreateRequest,
    CustomerUpdateRequest,
    CustomerResponse,
    CustomerListResponse,
)

from bamo.customers.service import (
    create_customer,
    get_customer,
    list_customers,
    update_customer,
    delete_customer,
    count_customers,
    CustomerAlreadyExistsError,
    CustomerNotFoundError,
)


router = APIRouter(
    prefix="/customers",
    tags=["Customer Management"],
)


@router.post(
    "/",
    response_model=CustomerResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_customer_endpoint(
    request: CustomerCreateRequest,
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """Create a customer for the authenticated tenant."""

    try:
        return create_customer(
            db=db,
            tenant_id=tenant.id,
            customer_data=request.model_dump(),
        )

    except CustomerAlreadyExistsError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A customer with this external ID already exists.",
        )


@router.get(
    "/",
    response_model=CustomerListResponse,
)
def list_customers_endpoint(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    is_active: bool | None = Query(default=None),
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """List customers belonging to the authenticated tenant."""

    customers = list_customers(
        db=db,
        tenant_id=tenant.id,
        limit=limit,
        offset=offset,
        is_active=is_active,
    )

    total = count_customers(
        db=db,
        tenant_id=tenant.id,
        is_active=is_active,
    )

    return CustomerListResponse(
        items=customers,
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{customer_id}",
    response_model=CustomerResponse,
)
def get_customer_endpoint(
    customer_id: UUID,
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """Retrieve one customer belonging to the authenticated tenant."""

    try:
        return get_customer(
            db=db,
            tenant_id=tenant.id,
            customer_id=customer_id,
        )

    except CustomerNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Customer not found.",
        )


@router.patch(
    "/{customer_id}",
    response_model=CustomerResponse,
)
def update_customer_endpoint(
    customer_id: UUID,
    request: CustomerUpdateRequest,
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """Update a customer belonging to the authenticated tenant."""

    try:
        return update_customer(
            db=db,
            tenant_id=tenant.id,
            customer_id=customer_id,
            update_data=request.model_dump(exclude_unset=True),
        )

    except CustomerNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Customer not found.",
        )


@router.delete(
    "/{customer_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_customer_endpoint(
    customer_id: UUID,
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """Delete a customer belonging to the authenticated tenant."""

    try:
        delete_customer(
            db=db,
            tenant_id=tenant.id,
            customer_id=customer_id,
        )

    except CustomerNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Customer not found.",
        )

    return Response(status_code=status.HTTP_204_NO_CONTENT)
