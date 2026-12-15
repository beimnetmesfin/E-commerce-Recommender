from dataclasses import dataclass
from uuid import UUID


@dataclass(frozen=True, slots=True)
class RecommendationContext:
    """
    Describes the context of a recommendation request.

    The context is independent of the retrieval strategy and business
    policy. It carries the identifiers and request information needed
    by later recommendation stages.
    """

    tenant_id: UUID
    customer_id: UUID | None = None
    session_id: str | None = None
    strategy: str | None = None
    reference_product_id: UUID | None = None
    request_id: UUID | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.tenant_id, UUID):
            raise ValueError("tenant_id must be a UUID.")

        optional_uuid_fields = {
            "customer_id": self.customer_id,
            "reference_product_id": self.reference_product_id,
            "request_id": self.request_id,
        }

        for field_name, value in optional_uuid_fields.items():
            if value is not None and not isinstance(value, UUID):
                raise ValueError(
                    f"{field_name} must be a UUID or None."
                )

        if self.session_id is not None:
            if (
                not isinstance(self.session_id, str)
                or not self.session_id.strip()
            ):
                raise ValueError(
                    "session_id must be a non-empty string or None."
                )

        if self.strategy is not None:
            if (
                not isinstance(self.strategy, str)
                or not self.strategy.strip()
            ):
                raise ValueError(
                    "strategy must be a non-empty string or None."
                )