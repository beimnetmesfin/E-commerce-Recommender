
from uuid import UUID

from pydantic import BaseModel, Field

from bamo.catalog.schemas import ProductResponse


class RecommendationItem(BaseModel):
    """A product candidate with its similarity score."""

    product: ProductResponse
    score: float


class RecommendationResponse(BaseModel):
    """Response containing semantically relevant products."""

    items: list[RecommendationItem]
    total: int = Field(ge=0)
    query: str


class SimilarProductsResponse(BaseModel):
    """Response containing products similar to a source product."""

    product_id: UUID
    items: list[RecommendationItem]
    total: int = Field(ge=0)


class PersonalizedRecommendationsResponse(BaseModel):
    """Response containing personalized products for a customer."""

    customer_id: UUID
    items: list[RecommendationItem]
    total: int = Field(ge=0)


class FrequentlyBoughtTogetherItem(BaseModel):
    """A product commonly purchased with the requested product."""

    product: ProductResponse
    order_support: int = Field(ge=1)


class FrequentlyBoughtTogetherResponse(BaseModel):
    """Products frequently purchased with a tenant-owned product."""

    product_id: UUID
    items: list[FrequentlyBoughtTogetherItem]
    total: int = Field(ge=0)


class ColdStartRecommendationItem(BaseModel):
    """A cold-start candidate with an optional trending score."""

    product: ProductResponse
    score: int | None


class ColdStartRecommendationsResponse(BaseModel):
    """Response containing cold-start product candidates."""

    items: list[ColdStartRecommendationItem]
    total: int = Field(ge=0)
