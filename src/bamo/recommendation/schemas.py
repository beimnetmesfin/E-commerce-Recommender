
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
