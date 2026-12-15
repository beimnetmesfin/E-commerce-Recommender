
from uuid import UUID

from sqlalchemy.orm import Session

from bamo.catalog.repository import list_active_products
from bamo.database.models.product import Product
from bamo.recommendation.candidate_generation.sources.trending import (
    TrendingCandidateSource,
)


class ColdStartCandidateSource:
    """
    Generate candidates for customers without sufficient personalization data.

    Trending products are retrieved first. If more candidates are needed,
    active catalog products fill the remaining slots.
    """

    def __init__(
        self,
        trending_source=None,
        catalog_repository=None,
    ):
        self.trending_source = (
            trending_source
            if trending_source is not None
            else TrendingCandidateSource()
        )
        self.catalog_repository = (
            catalog_repository
            if catalog_repository is not None
            else list_active_products
        )

    @staticmethod
    def _normalize_tenant_id(tenant_id: UUID | str) -> UUID:
        if isinstance(tenant_id, UUID):
            return tenant_id

        try:
            return UUID(str(tenant_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid tenant ID.") from exc

    @staticmethod
    def _validate_limit(limit: int) -> None:
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 100
        ):
            raise ValueError("Limit must be between 1 and 100.")

    def retrieve_cold_start_products(
        self,
        db: Session,
        tenant_id: UUID | str,
        limit: int = 10,
    ) -> list[tuple[Product, int | None]]:
        """
        Return trending products followed by active catalog products.

        Trending candidates retain their event-based scores. Catalog fallback
        candidates have a None score because they were not returned by the
        trending retrieval.
        """
        tenant_id = self._normalize_tenant_id(tenant_id)
        self._validate_limit(limit)

        trending_results = self.trending_source.retrieve_trending_products(
            db=db,
            tenant_id=tenant_id,
            limit=limit,
        )

        results: list[tuple[Product, int | None]] = []
        seen: set[UUID] = set()

        for product, score in trending_results:
            if product.id in seen:
                continue

            results.append((product, score))
            seen.add(product.id)

            if len(results) >= limit:
                return results

        remaining = limit - len(results)

        if remaining <= 0:
            return results

        # Pass a snapshot so later changes to `seen` cannot mutate
        # the repository argument.
        catalog_products = self.catalog_repository(
            db=db,
            tenant_id=tenant_id,
            limit=remaining,
            exclude_product_ids=set(seen),
        )

        for product in catalog_products:
            if product.id in seen:
                continue

            results.append((product, None))
            seen.add(product.id)

            if len(results) >= limit:
                break

        return results
