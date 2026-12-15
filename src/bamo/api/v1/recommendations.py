
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from bamo.catalog.service import (
    get_product,
    ProductNotFoundError,
)
from bamo.customers.service import (
    get_customer,
    CustomerNotFoundError,
)
from bamo.database.models.tenant import Tenant
from bamo.database.session import get_db
from bamo.dependencies import get_current_tenant
from bamo.config import get_settings
from bamo.caching.generation import get_recommendation_cache_generation
from bamo.caching.recommendation_cache import RecommendationCache
from bamo.recommendation.schemas import (
    RecommendationItem,
    RecommendationResponse,
    SimilarProductsResponse,
    PersonalizedRecommendationsResponse,
    FrequentlyBoughtTogetherItem,
    FrequentlyBoughtTogetherResponse,
    ColdStartRecommendationItem,
    ColdStartRecommendationsResponse,
)
from bamo.recommendation.candidate_generation.candidate import (
    CandidateStrategy,
)
from bamo.recommendation.business_rules.context import (
    RecommendationContext,
)
from bamo.recommendation.orchestration.api_schemas import (
    RecommendationOrchestrationRequest,
    RecommendationOrchestrationResponse,
    OrchestratedRecommendationItem,
    StrategyContributionResponse,
)
from bamo.recommendation.service import (
    RecommendationIndexNotReadyError,
    RecommendationProductNotFoundError,
    RecommendationService,
    get_recommendation_service,
)


router = APIRouter(
    prefix="/recommendations",
    tags=["Recommendations"],
)


# ---------------------------------------------------------------------
# Endpoint-specific cache request models
# ---------------------------------------------------------------------

class SearchCacheRequest(BaseModel):
    query: str
    limit: int


class SimilarProductsCacheRequest(BaseModel):
    product_id: UUID
    limit: int


class FrequentlyBoughtTogetherCacheRequest(BaseModel):
    product_id: UUID
    limit: int
    min_support: int


class PersonalizedCacheRequest(BaseModel):
    customer_id: UUID
    limit: int


class ColdStartCacheRequest(BaseModel):
    limit: int


# ---------------------------------------------------------------------
# Shared cache helpers
# ---------------------------------------------------------------------

def _get_recommendation_cache(
    http_request: Request,
    db: Session,
    tenant_id: UUID,
) -> tuple[RecommendationCache, int | None]:
    """
    Build the request-scoped cache and obtain the tenant generation.

    PostgreSQL remains the source of truth for cache generation.
    When Redis is unavailable or disabled, generation lookup is skipped.
    """

    settings = get_settings()

    cache = RecommendationCache(
        redis_client=getattr(
            http_request.app.state,
            "redis_client",
            None,
        ),
        ttl_seconds=settings.redis_recommendation_ttl,
        metrics=getattr(
            http_request.app.state,
            "cache_metrics",
            None,
        ),
    )

    if not cache.enabled:
        return cache, None

    generation = get_recommendation_cache_generation(
        db=db,
        tenant_id=tenant_id,
    )

    return cache, generation


def _get_cached_response(
    cache: RecommendationCache,
    tenant_id: UUID,
    generation: int | None,
    namespace: str,
    request: BaseModel,
    response_model: type[BaseModel],
):
    """Return a cached response when caching is available."""

    if generation is None:
        return None

    return cache.get(
        tenant_id=tenant_id,
        generation=generation,
        namespace=namespace,
        request=request,
        response_model=response_model,
    )


def _store_cached_response(
    cache: RecommendationCache,
    tenant_id: UUID,
    generation: int | None,
    namespace: str,
    request: BaseModel,
    response: BaseModel,
) -> None:
    """Store a successfully generated response when caching is available."""

    if generation is None:
        return

    cache.set(
        tenant_id=tenant_id,
        generation=generation,
        namespace=namespace,
        request=request,
        response=response,
    )


# ---------------------------------------------------------------------
# Semantic search
# ---------------------------------------------------------------------

@router.get(
    "/search",
    response_model=RecommendationResponse,
)
def search_recommendations(
    http_request: Request,
    query: str = Query(
        min_length=1,
        max_length=1000,
        pattern=r".*\S.*",
    ),
    limit: int = Query(default=10, ge=1, le=100),
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
    recommendation_service: RecommendationService = Depends(
        get_recommendation_service
    ),
):
    """Retrieve relevant products for the authenticated tenant."""

    cache_request = SearchCacheRequest(
        query=query,
        limit=limit,
    )

    cache, generation = _get_recommendation_cache(
        http_request=http_request,
        db=db,
        tenant_id=tenant.id,
    )

    cached_response = _get_cached_response(
        cache=cache,
        tenant_id=tenant.id,
        generation=generation,
        namespace="search",
        request=cache_request,
        response_model=RecommendationResponse,
    )

    if cached_response is not None:
        return cached_response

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

    response = RecommendationResponse(
        query=query.strip(),
        total=len(results),
        items=[
            RecommendationItem(product=product, score=score)
            for product, score in results
        ],
    )

    _store_cached_response(
        cache=cache,
        tenant_id=tenant.id,
        generation=generation,
        namespace="search",
        request=cache_request,
        response=response,
    )

    return response


# ---------------------------------------------------------------------
# Similar products
# ---------------------------------------------------------------------

@router.get(
    "/products/{product_id}/similar",
    response_model=SimilarProductsResponse,
)
def get_similar_products(
    product_id: UUID,
    http_request: Request,
    limit: int = Query(default=10, ge=1, le=100),
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
    recommendation_service: RecommendationService = Depends(
        get_recommendation_service
    ),
):
    """Retrieve products similar to a product owned by the tenant."""

    # Validate ownership before accessing Redis.
    try:
        get_product(
            db=db,
            tenant_id=tenant.id,
            product_id=product_id,
        )

    except ProductNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Product not found.",
        )

    cache_request = SimilarProductsCacheRequest(
        product_id=product_id,
        limit=limit,
    )

    cache, generation = _get_recommendation_cache(
        http_request=http_request,
        db=db,
        tenant_id=tenant.id,
    )

    cached_response = _get_cached_response(
        cache=cache,
        tenant_id=tenant.id,
        generation=generation,
        namespace="similar_products",
        request=cache_request,
        response_model=SimilarProductsResponse,
    )

    if cached_response is not None:
        return cached_response

    try:
        results = recommendation_service.retrieve_similar_products(
            db=db,
            tenant_id=tenant.id,
            product_id=product_id,
            limit=limit,
        )

    except RecommendationProductNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Product not found.",
        )

    except RecommendationIndexNotReadyError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The recommendation index is not available yet.",
        )

    response = SimilarProductsResponse(
        product_id=product_id,
        total=len(results),
        items=[
            RecommendationItem(product=product, score=score)
            for product, score in results
        ],
    )

    _store_cached_response(
        cache=cache,
        tenant_id=tenant.id,
        generation=generation,
        namespace="similar_products",
        request=cache_request,
        response=response,
    )

    return response


# ---------------------------------------------------------------------
# Frequently bought together
# ---------------------------------------------------------------------

@router.get(
    "/products/{product_id}/frequently-bought-together",
    response_model=FrequentlyBoughtTogetherResponse,
)
def get_frequently_bought_together(
    product_id: UUID,
    http_request: Request,
    limit: int = Query(default=10, ge=1, le=100),
    min_support: int = Query(default=2, ge=1),
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
    recommendation_service: RecommendationService = Depends(
        get_recommendation_service
    ),
):
    """
    Retrieve products frequently purchased with a tenant-owned product.

    Only eligible, tenant-owned products and real order history are used.
    """

    # Validate ownership before accessing Redis.
    try:
        get_product(
            db=db,
            tenant_id=tenant.id,
            product_id=product_id,
        )

    except ProductNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Product not found.",
        )

    cache_request = FrequentlyBoughtTogetherCacheRequest(
        product_id=product_id,
        limit=limit,
        min_support=min_support,
    )

    cache, generation = _get_recommendation_cache(
        http_request=http_request,
        db=db,
        tenant_id=tenant.id,
    )

    cached_response = _get_cached_response(
        cache=cache,
        tenant_id=tenant.id,
        generation=generation,
        namespace="frequently_bought_together",
        request=cache_request,
        response_model=FrequentlyBoughtTogetherResponse,
    )

    if cached_response is not None:
        return cached_response

    results = (
        recommendation_service.retrieve_frequently_bought_together(
            db=db,
            tenant_id=tenant.id,
            product_id=product_id,
            limit=limit,
            min_support=min_support,
        )
    )

    response = FrequentlyBoughtTogetherResponse(
        product_id=product_id,
        total=len(results),
        items=[
            FrequentlyBoughtTogetherItem(
                product=product,
                order_support=order_support,
            )
            for product, order_support in results
        ],
    )

    _store_cached_response(
        cache=cache,
        tenant_id=tenant.id,
        generation=generation,
        namespace="frequently_bought_together",
        request=cache_request,
        response=response,
    )

    return response


# ---------------------------------------------------------------------
# Personalized recommendations
# ---------------------------------------------------------------------

@router.get(
    "/personalized/{customer_id}",
    response_model=PersonalizedRecommendationsResponse,
)
def get_personalized_recommendations(
    customer_id: UUID,
    http_request: Request,
    limit: int = Query(default=10, ge=1, le=100),
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
    recommendation_service: RecommendationService = Depends(
        get_recommendation_service
    ),
):
    """Retrieve personalized products for a tenant-owned customer."""

    # Validate ownership before accessing Redis.
    try:
        get_customer(
            db=db,
            tenant_id=tenant.id,
            customer_id=customer_id,
        )

    except CustomerNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Customer not found.",
        )

    cache_request = PersonalizedCacheRequest(
        customer_id=customer_id,
        limit=limit,
    )

    cache, generation = _get_recommendation_cache(
        http_request=http_request,
        db=db,
        tenant_id=tenant.id,
    )

    cached_response = _get_cached_response(
        cache=cache,
        tenant_id=tenant.id,
        generation=generation,
        namespace="personalized",
        request=cache_request,
        response_model=PersonalizedRecommendationsResponse,
    )

    if cached_response is not None:
        return cached_response

    try:
        results = recommendation_service.retrieve_personalized_products(
            db=db,
            tenant_id=tenant.id,
            customer_id=customer_id,
            limit=limit,
        )

    except RecommendationIndexNotReadyError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The recommendation index is not available yet.",
        )

    response = PersonalizedRecommendationsResponse(
        customer_id=customer_id,
        total=len(results),
        items=[
            RecommendationItem(product=product, score=score)
            for product, score in results
        ],
    )

    _store_cached_response(
        cache=cache,
        tenant_id=tenant.id,
        generation=generation,
        namespace="personalized",
        request=cache_request,
        response=response,
    )

    return response


# ---------------------------------------------------------------------
# Cold-start recommendations
# ---------------------------------------------------------------------

@router.get(
    "/cold-start",
    response_model=ColdStartRecommendationsResponse,
)
def get_cold_start_recommendations(
    http_request: Request,
    limit: int = Query(default=10, ge=1, le=100),
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
    recommendation_service: RecommendationService = Depends(
        get_recommendation_service
    ),
):
    """
    Retrieve cold-start recommendations for the authenticated tenant.

    Trending products are returned first. Active catalog products fill
    any remaining slots. This strategy does not require a FAISS index.
    """

    cache_request = ColdStartCacheRequest(
        limit=limit,
    )

    cache, generation = _get_recommendation_cache(
        http_request=http_request,
        db=db,
        tenant_id=tenant.id,
    )

    cached_response = _get_cached_response(
        cache=cache,
        tenant_id=tenant.id,
        generation=generation,
        namespace="cold_start",
        request=cache_request,
        response_model=ColdStartRecommendationsResponse,
    )

    if cached_response is not None:
        return cached_response

    results = recommendation_service.retrieve_cold_start_products(
        db=db,
        tenant_id=tenant.id,
        limit=limit,
    )

    response = ColdStartRecommendationsResponse(
        total=len(results),
        items=[
            ColdStartRecommendationItem(
                product=product,
                score=score,
            )
            for product, score in results
        ],
    )

    _store_cached_response(
        cache=cache,
        tenant_id=tenant.id,
        generation=generation,
        namespace="cold_start",
        request=cache_request,
        response=response,
    )

    return response


# ---------------------------------------------------------------------
# Recommendation orchestration
# ---------------------------------------------------------------------

@router.post(
    "/orchestrate",
    response_model=RecommendationOrchestrationResponse,
)
def orchestrate_recommendations(
    request: RecommendationOrchestrationRequest,
    http_request: Request,
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
    recommendation_service: RecommendationService = Depends(
        get_recommendation_service
    ),
):
    """
    Generate recommendations using one or more selected strategies.

    Tenant and reference ownership are validated before cache access.
    Redis is optional and failures never interrupt recommendation
    generation.
    """

    strategies = set(request.strategies)

    # Validate referenced product ownership before cache access.
    product_required = bool(
        strategies
        & {
            CandidateStrategy.SIMILAR_PRODUCTS,
            CandidateStrategy.FREQUENTLY_BOUGHT_TOGETHER,
        }
    )

    if product_required:
        try:
            get_product(
                db=db,
                tenant_id=tenant.id,
                product_id=request.product_id,
            )

        except ProductNotFoundError:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Product not found.",
            )

    # Validate customer ownership before cache access.
    if CandidateStrategy.PERSONALIZED in strategies:
        try:
            get_customer(
                db=db,
                tenant_id=tenant.id,
                customer_id=request.customer_id,
            )

        except CustomerNotFoundError:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Customer not found.",
            )

    cache, cache_generation = _get_recommendation_cache(
        http_request=http_request,
        db=db,
        tenant_id=tenant.id,
    )

    cached_response = _get_cached_response(
        cache=cache,
        tenant_id=tenant.id,
        generation=cache_generation,
        namespace="orchestrate",
        request=request,
        response_model=RecommendationOrchestrationResponse,
    )

    if cached_response is not None:
        return cached_response

    candidates = []

    try:
        for strategy in request.strategies:
            if strategy == CandidateStrategy.SEMANTIC_SEARCH:
                candidates.extend(
                    recommendation_service.retrieve_candidates_with_metadata(
                        db=db,
                        tenant_id=tenant.id,
                        query=request.query,
                        limit=request.candidate_limit,
                    )
                )

            elif strategy == CandidateStrategy.SIMILAR_PRODUCTS:
                candidates.extend(
                    recommendation_service.retrieve_similar_products_with_metadata(
                        db=db,
                        tenant_id=tenant.id,
                        product_id=request.product_id,
                        limit=request.candidate_limit,
                    )
                )

            elif strategy == CandidateStrategy.PERSONALIZED:
                candidates.extend(
                    recommendation_service.retrieve_personalized_products_with_metadata(
                        db=db,
                        tenant_id=tenant.id,
                        customer_id=request.customer_id,
                        limit=request.candidate_limit,
                    )
                )

            elif strategy == CandidateStrategy.TRENDING:
                candidates.extend(
                    recommendation_service.retrieve_trending_products_with_metadata(
                        db=db,
                        tenant_id=tenant.id,
                        limit=request.candidate_limit,
                    )
                )

            elif strategy == CandidateStrategy.FREQUENTLY_BOUGHT_TOGETHER:
                candidates.extend(
                    recommendation_service.retrieve_frequently_bought_together_with_metadata(
                        db=db,
                        tenant_id=tenant.id,
                        product_id=request.product_id,
                        limit=request.candidate_limit,
                        min_support=request.min_support,
                    )
                )

            elif strategy == CandidateStrategy.COLD_START:
                candidates.extend(
                    recommendation_service.retrieve_cold_start_products_with_metadata(
                        db=db,
                        tenant_id=tenant.id,
                        limit=request.candidate_limit,
                    )
                )

    except RecommendationProductNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Product not found.",
        )

    except RecommendationIndexNotReadyError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The recommendation index is not available yet.",
        )

    context = RecommendationContext(
        tenant_id=tenant.id,
        customer_id=request.customer_id,
        reference_product_id=request.product_id,
        strategy="orchestrated",
    )

    result = recommendation_service.orchestrate_candidates(
        candidates=candidates,
        context=context,
    )

    # Apply the request limit after orchestration and diversity.
    final_recommendations = result.recommendations[:request.limit]

    items = []

    for recommendation in final_recommendations:
        candidate = recommendation.candidate

        contributions = [
            StrategyContributionResponse(
                strategy=contribution.strategy,
                strategy_rank=contribution.strategy_rank,
                ranking_score=contribution.ranking_score,
                fusion_score=contribution.fusion_score,
                raw_score=contribution.candidate.raw_score,
                score_type=contribution.candidate.score_type,
            )
            for contribution in recommendation.contributions
        ]

        items.append(
            OrchestratedRecommendationItem(
                product=candidate.product,
                score=recommendation.score,
                rank=recommendation.rank,
                strategy=candidate.strategy,
                contributions=contributions,
            )
        )

    response = RecommendationOrchestrationResponse(
        items=items,
        total=len(items),
        total_excluded=result.total_excluded,
    )

    _store_cached_response(
        cache=cache,
        tenant_id=tenant.id,
        generation=cache_generation,
        namespace="orchestrate",
        request=request,
        response=response,
    )

    return response

