
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    status,
)
from sqlalchemy.orm import Session

from bamo.database.session import get_db
from bamo.database.models.tenant import Tenant
from bamo.dependencies import get_current_tenant

from bamo.events.schemas import (
    EventCreateRequest,
    EventResponse,
    EventListResponse,
    EventType,
)

from bamo.events.service import (
    create_event,
    get_event,
    list_events,
    count_events,
    CustomerNotFoundError,
    ProductNotFoundError,
    EventNotFoundError,
)


router = APIRouter(
    prefix="/events",
    tags=["Event Management"],
)


@router.post(
    "/",
    response_model=EventResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_event_endpoint(
    request: EventCreateRequest,
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """Record an event for the authenticated tenant."""

    try:
        return create_event(
            db=db,
            tenant_id=tenant.id,
            event_data=request.model_dump(exclude_none=True),
        )

    except ProductNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Product not found.",
        )

    except CustomerNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Customer not found.",
        )


@router.get(
    "/",
    response_model=EventListResponse,
)
def list_events_endpoint(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    customer_id: UUID | None = Query(default=None),
    product_id: UUID | None = Query(default=None),
    event_type: EventType | None = Query(default=None),
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """List events belonging to the authenticated tenant."""

    events = list_events(
        db=db,
        tenant_id=tenant.id,
        limit=limit,
        offset=offset,
        customer_id=customer_id,
        product_id=product_id,
        event_type=event_type,
    )

    total = count_events(
        db=db,
        tenant_id=tenant.id,
        customer_id=customer_id,
        product_id=product_id,
        event_type=event_type,
    )

    return EventListResponse(
        items=events,
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{event_id}",
    response_model=EventResponse,
)
def get_event_endpoint(
    event_id: UUID,
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """Retrieve an event belonging to the authenticated tenant."""

    try:
        return get_event(
            db=db,
            tenant_id=tenant.id,
            event_id=event_id,
        )

    except EventNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Event not found.",
        )
