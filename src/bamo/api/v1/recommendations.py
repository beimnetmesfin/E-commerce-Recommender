
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from bamo.database.models.tenant import Tenant
from bamo.database.session import get_db
from bamo.dependencies import get_current_tenant
from bamo.recommendation.schemas import (
    RecommendationItem,
    RecommendationResponse,
)
from bamo.recommendation.service import (
    RecommendationIndexNotReadyError,
    RecommendationService,
    get_recommendation_service,
)


router = APIRouter(
    prefix="/recommendations",
    tags=["Recommendations"],
)


@router.get(
    "/search",
    response_model=RecommendationResponse,
)
def search_recommendations(
    query: str = Query(min_length=1, max_length=1000,pattern=r".*\S.*"),
    limit: int = Query(default=10, ge=1, le=100),
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
    recommendation_service: RecommendationService = Depends(
        get_recommendation_service
    ),
):
    """Retrieve relevant products for the authenticated tenant."""

    try:
        results = recommendation_service.retrieve_candidates(
            db=db,
            tenant_id=tenant.id,
            query=query,
            limit=limit,
        )

    except RecommendationIndexNotReadyError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The recommendation index is not available yet.",
        )

    return RecommendationResponse(
        query=query.strip(),
        total=len(results),
        items=[
            RecommendationItem(
                product=product,
                score=score,
            )
            for product, score in results
        ],
    )
