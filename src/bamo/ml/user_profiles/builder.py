from dataclasses import dataclass
from uuid import UUID

import numpy as np
from sqlalchemy import case, desc, func, select
from sqlalchemy.orm import Session

from bamo.database.models.customer import Customer
from bamo.database.models.event import Event
from bamo.database.models.product import Product
from bamo.ml.embeddings.service import EmbeddingService
from bamo.ml.feature_engineering.product_text import build_product_text
from bamo.recommendation.analytics.repository import EVENT_WEIGHTS


@dataclass(frozen=True)
class UserProfileVector:
    """A customer's preference vector and interaction history."""

    embedding: np.ndarray
    interacted_product_ids: tuple[UUID, ...]


class UserProfileBuilder:
    """
    Build customer preference vectors from real interaction history.

    The strongest interactions are used to calculate the profile vector.
    All tenant-owned interacted product IDs are retained for recommendation
    exclusion, independently of the profile calculation history limit.
    """

    def __init__(
        self,
        embedding_service: EmbeddingService,
        max_history_products: int = 100,
    ) -> None:
        if (
            not isinstance(max_history_products, int)
            or isinstance(max_history_products, bool)
            or max_history_products <= 0
        ):
            raise ValueError(
                "Maximum history products must be a positive integer."
            )

        self.embedding_service = embedding_service
        self.max_history_products = max_history_products

    @staticmethod
    def _normalize_id(value: UUID, field_name: str) -> UUID:
        if isinstance(value, UUID):
            return value

        try:
            return UUID(str(value))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError(f"Invalid {field_name}.") from exc

    def build(
        self,
        db: Session,
        tenant_id: UUID,
        customer_id: UUID,
    ) -> UserProfileVector | None:
        """Build a normalized profile vector for an active customer."""

        tenant_id = self._normalize_id(tenant_id, "tenant ID")
        customer_id = self._normalize_id(customer_id, "customer ID")

        customer_statement = select(Customer.id).where(
            Customer.id == customer_id,
            Customer.tenant_id == tenant_id,
            Customer.is_active.is_(True),
        )

        if db.scalar(customer_statement) is None:
            return None

        # Keep every tenant-owned product the customer has interacted with.
        # This list is independent of the profile calculation limit.
        # Join Product to protect this query even if malformed event data
        # exists outside the database's composite foreign-key guarantees.
        interacted_ids_statement = (
            select(Event.product_id)
            .select_from(Event)
            .join(
                Product,
                (Product.id == Event.product_id)
                & (Product.tenant_id == Event.tenant_id),
            )
            .where(
                Event.tenant_id == tenant_id,
                Event.customer_id == customer_id,
                Product.tenant_id == tenant_id,
            )
            .distinct()
        )

        interacted_product_ids = tuple(
            db.scalars(interacted_ids_statement).all()
        )

        if not interacted_product_ids:
            return None

        interaction_weight = case(
            EVENT_WEIGHTS,
            value=Event.event_type,
            else_=0,
        )

        total_weight = func.sum(interaction_weight).label(
            "interaction_weight"
        )

        latest_interaction = func.max(
            Event.occurred_at
        ).label("latest_interaction")

        statement = (
            select(
                Product,
                total_weight,
                latest_interaction,
            )
            .select_from(Event)
            .join(
                Product,
                (Product.id == Event.product_id)
                & (Product.tenant_id == Event.tenant_id),
            )
            .where(
                Event.tenant_id == tenant_id,
                Event.customer_id == customer_id,
                Product.tenant_id == tenant_id,
                Product.is_active.is_(True),
            )
            .group_by(Product.id)
            .order_by(
                desc("interaction_weight"),
                desc("latest_interaction"),
                Product.id,
            )
            .limit(self.max_history_products)
        )

        rows = db.execute(statement).all()

        if not rows:
            return None

        products = [row[0] for row in rows]

        weights = np.asarray(
            [float(row[1]) for row in rows],
            dtype=np.float32,
        )

        if not np.isfinite(weights).all() or np.any(weights <= 0):
            raise ValueError("Invalid interaction weights.")

        product_texts = [
            build_product_text(product)
            for product in products
        ]

        cached_encoder = getattr(
            self.embedding_service,
            "encode_cached_product_texts",
            None,
        )

        if callable(cached_encoder):
            encoded = cached_encoder(
                product_texts,
                tenant_id=str(tenant_id),
            )
        else:
            # Retain compatibility with lightweight test doubles and
            # embedding implementations without product-cache support.
            encoded = self.embedding_service.encode(product_texts)

        product_embeddings = np.asarray(
            encoded,
            dtype=np.float32,
        )

        expected_shape = (
            len(products),
            self.embedding_service.dimension,
        )

        if product_embeddings.shape != expected_shape:
            raise ValueError(
                f"Unexpected product embedding shape: "
                f"{product_embeddings.shape}."
            )

        if not np.isfinite(product_embeddings).all():
            raise ValueError(
                "Product embeddings contain invalid numeric values."
            )

        profile_vector = np.average(
            product_embeddings,
            axis=0,
            weights=weights,
        ).astype(np.float32)

        norm = float(np.linalg.norm(profile_vector))

        if not np.isfinite(norm) or norm <= 1e-12:
            return None

        profile_vector /= norm
        profile_vector = profile_vector.reshape(1, -1)

        return UserProfileVector(
            embedding=profile_vector,
            interacted_product_ids=interacted_product_ids,
        )
