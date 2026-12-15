
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from bamo.catalog.schemas import ProductResponse
from bamo.recommendation.candidate_generation.candidate import (
    CandidateScoreType,
    CandidateStrategy,
)


class RecommendationOrchestrationRequest(BaseModel):
    """Request to generate recommendations using selected strategies."""

    model_config = ConfigDict(extra="forbid")

    strategies: list[CandidateStrategy] = Field(
        min_length=1,
        max_length=6,
    )
    query: str | None = Field(default=None, max_length=1000)
    product_id: UUID | None = None
    customer_id: UUID | None = None

    limit: int = Field(default=10, ge=1, le=10)
    candidate_limit: int = Field(default=50, ge=1, le=100)
    min_support: int = Field(default=2, ge=1)

    @field_validator("query")
    @classmethod
    def normalize_query(cls, value: str | None) -> str | None:
        if value is None:
            return None

        value = value.strip()

        if not value:
            raise ValueError("query cannot be empty.")

        return value

    @field_validator("strategies")
    @classmethod
    def validate_unique_strategies(
        cls,
        value: list[CandidateStrategy],
    ) -> list[CandidateStrategy]:
        if len(value) != len(set(value)):
            raise ValueError("Strategies must not contain duplicates.")

        return value

    @model_validator(mode="after")
    def validate_strategy_inputs(self):
        if (
            CandidateStrategy.SEMANTIC_SEARCH in self.strategies
            and self.query is None
        ):
            raise ValueError(
                "query is required for semantic_search."
            )

        if (
            CandidateStrategy.SIMILAR_PRODUCTS in self.strategies
            and self.product_id is None
        ):
            raise ValueError(
                "product_id is required for similar_products."
            )

        if (
            CandidateStrategy.FREQUENTLY_BOUGHT_TOGETHER
            in self.strategies
            and self.product_id is None
        ):
            raise ValueError(
                "product_id is required for frequently_bought_together."
            )

        if (
            CandidateStrategy.PERSONALIZED in self.strategies
            and self.customer_id is None
        ):
            raise ValueError(
                "customer_id is required for personalized."
            )

        return self


class StrategyContributionResponse(BaseModel):
    """One strategy's contribution to a final recommendation."""

    strategy: CandidateStrategy
    strategy_rank: int = Field(ge=1)
    ranking_score: float = Field(ge=0, le=1)
    fusion_score: float = Field(ge=0)
    raw_score: int | float | None
    score_type: CandidateScoreType


class OrchestratedRecommendationItem(BaseModel):
    """A final product recommendation with strategy provenance."""

    product: ProductResponse
    score: float = Field(ge=0)
    rank: int = Field(ge=1)
    strategy: CandidateStrategy
    contributions: list[StrategyContributionResponse]


class RecommendationOrchestrationResponse(BaseModel):
    """Final recommendations produced by the orchestration pipeline."""

    items: list[OrchestratedRecommendationItem]
    total: int = Field(ge=0)
    total_excluded: int = Field(ge=0)
