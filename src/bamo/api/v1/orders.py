
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from bamo.database.session import get_db
from bamo.database.models.tenant import Tenant
from bamo.dependencies import get_current_tenant

from bamo.orders.schemas import (
    OrderCreateRequest,
    OrderResponse,
    OrderListResponse,
    OrderStatus,
)

from bamo.orders.service import (
    create_order,
    get_order,
    list_orders,
    count_orders,
    OrderAlreadyExistsError,
    OrderNotFoundError,
    OrderCustomerNotFoundError,
    OrderProductNotFoundError,
)


router = APIRouter(
    prefix="/orders",
    tags=["Order Management"],
)


@router.post(
    "/",
    response_model=OrderResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_order_endpoint(
    request: OrderCreateRequest,
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """Create an order and its items for the authenticated tenant."""

    try:
        return create_order(
            db=db,
            tenant_id=tenant.id,
            order_data=request.model_dump(),
        )

    except OrderAlreadyExistsError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An order with this external ID already exists.",
        )

    except OrderCustomerNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Customer not found.",
        )

    except OrderProductNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="One or more products were not found.",
        )


@router.get(
    "/",
    response_model=OrderListResponse,
)
def list_orders_endpoint(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    order_status: OrderStatus | None = Query(
        default=None,
        alias="status",
    ),
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """List orders belonging to the authenticated tenant."""

    orders = list_orders(
        db=db,
        tenant_id=tenant.id,
        limit=limit,
        offset=offset,
        status=order_status,
    )

    total = count_orders(
        db=db,
        tenant_id=tenant.id,
        status=order_status,
    )

    return OrderListResponse(
        items=orders,
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{order_id}",
    response_model=OrderResponse,
)
def get_order_endpoint(
    order_id: UUID,
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """Retrieve an order belonging to the authenticated tenant."""

    try:
        return get_order(
            db=db,
            tenant_id=tenant.id,
            order_id=order_id,
        )

    except OrderNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Order not found.",
        )
