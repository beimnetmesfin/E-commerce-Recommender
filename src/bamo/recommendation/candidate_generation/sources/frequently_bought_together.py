
from uuid import UUID

from sqlalchemy.orm import Session

from bamo.database.models.product import Product
from bamo.recommendation.analytics.repository import (
    get_frequently_bought_together,
)


class FrequentlyBoughtTogetherCandidateSource:
    """Generate candidates from products purchased in the same orders."""

    def __init__(self, repository=None):
        self.repository = repository or get_frequently_bought_together

    def retrieve_frequently_bought_together(
        self,
        db: Session,
        tenant_id: UUID,
        product_id: UUID,
        limit: int = 10,
        min_support: int = 2,
    ) -> list[tuple[Product, int]]:
        """
        Return products frequently purchased alongside the target product.

        Each support score represents the number of distinct eligible
        orders containing both the target and candidate product.
        """
        try:
            tenant_id = UUID(str(tenant_id))
        except (TypeError, ValueError, AttributeError) as exc:
            raise ValueError("Invalid tenant ID.") from exc

        try:
            product_id = UUID(str(product_id))
        except (TypeError, ValueError, AttributeError) as exc:
            raise ValueError("Invalid product ID.") from exc

        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 100
        ):
            raise ValueError("Limit must be between 1 and 100.")

        if (
            isinstance(min_support, bool)
            or not isinstance(min_support, int)
            or min_support < 1
        ):
            raise ValueError(
                "Minimum support must be a positive integer."
            )

        return self.repository(
            db=db,
            tenant_id=tenant_id,
            product_id=product_id,
            limit=limit,
            min_support=min_support,
        )
