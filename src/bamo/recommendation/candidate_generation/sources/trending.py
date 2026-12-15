
from datetime import datetime, timedelta, timezone
from uuid import UUID

from sqlalchemy.orm import Session

from bamo.database.models.product import Product
from bamo.recommendation.analytics.repository import (
    get_trending_products,
)


TRENDING_WINDOW_DAYS = 7


class TrendingCandidateSource:
    """
    Retrieve popular products using weighted recent interactions.

    Popularity is calculated by the analytics repository.
    This source applies a rolling seven-day window and validates
    the tenant and result limit.
    """

    def __init__(
        self,
        repository=None,
        clock=None,
    ):
        self.repository = repository or get_trending_products
        self.clock = clock or (
            lambda: datetime.now(timezone.utc)
        )

    @staticmethod
    def _normalize_tenant_id(tenant_id: UUID) -> UUID:
        if isinstance(tenant_id, UUID):
            return tenant_id

        try:
            return UUID(str(tenant_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid tenant ID.") from exc

    @staticmethod
    def _validate_limit(limit: int) -> None:
        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or not 1 <= limit <= 100
        ):
            raise ValueError("Limit must be between 1 and 100.")

    def retrieve_trending_products(
        self,
        db: Session,
        tenant_id: UUID,
        limit: int = 10,
    ) -> list[tuple[Product, int]]:
        """Return popular active products for one tenant."""

        tenant_id = self._normalize_tenant_id(tenant_id)
        self._validate_limit(limit)

        current_time = self.clock()

        if (
            not isinstance(current_time, datetime)
            or current_time.tzinfo is None
            or current_time.utcoffset() is None
        ):
            raise ValueError("Clock must return a timezone-aware datetime.")

        since = current_time - timedelta(
            days=TRENDING_WINDOW_DAYS
        )

        return self.repository(
            db=db,
            tenant_id=tenant_id,
            since=since,
            limit=limit,
        )
