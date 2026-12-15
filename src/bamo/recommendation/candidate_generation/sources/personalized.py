
from uuid import UUID

from sqlalchemy.orm import Session

from bamo.database.models.product import Product
from bamo.ml.user_profiles.builder import UserProfileBuilder
from bamo.recommendation.candidate_generation.sources.semantic import (
    SemanticCandidateSource,
)


class PersonalizedCandidateSource:
    """
    Generate personalized product candidates using a customer profile.

    Reuses the tenant-specific semantic retrieval infrastructure.
    """

    def __init__(
        self,
        profile_builder: UserProfileBuilder,
        semantic_source: SemanticCandidateSource,
    ) -> None:
        self.profile_builder = profile_builder
        self.semantic_source = semantic_source

    @staticmethod
    def _normalize_tenant_id(tenant_id: UUID) -> UUID:
        if isinstance(tenant_id, UUID):
            return tenant_id

        try:
            return UUID(str(tenant_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid tenant ID.") from exc

    @staticmethod
    def _normalize_customer_id(customer_id: UUID) -> UUID:
        if isinstance(customer_id, UUID):
            return customer_id

        try:
            return UUID(str(customer_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid customer ID.") from exc

    @staticmethod
    def _validate_limit(limit: int) -> None:
        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or not 1 <= limit <= 100
        ):
            raise ValueError("Limit must be between 1 and 100.")

    def retrieve_personalized_products(
        self,
        db: Session,
        tenant_id: UUID,
        customer_id: UUID,
        limit: int = 10,
    ) -> list[tuple[Product, float]]:
        """
        Retrieve personalized products for an active tenant customer.

        Returns an empty list when the customer has no usable profile.
        Previously interacted products are excluded.
        """

        tenant_id = self._normalize_tenant_id(tenant_id)
        customer_id = self._normalize_customer_id(customer_id)
        self._validate_limit(limit)

        profile = self.profile_builder.build(
            db=db,
            tenant_id=tenant_id,
            customer_id=customer_id,
        )

        if profile is None:
            return []

        return self.semantic_source.retrieve_by_embedding(
            db=db,
            tenant_id=tenant_id,
            query_embedding=profile.embedding,
            limit=limit,
            exclude_product_ids=profile.interacted_product_ids,
        )
