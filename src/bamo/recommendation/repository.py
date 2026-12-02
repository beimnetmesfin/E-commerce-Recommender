
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from bamo.database.models.product import Product


# Maximum number of products returned in one database batch.
MAX_INDEX_BATCH_SIZE = 1000

# Default batch size for catalog indexing.
DEFAULT_INDEX_BATCH_SIZE = 500


def list_indexable_products(
    db: Session,
    tenant_id: UUID,
    limit: int = DEFAULT_INDEX_BATCH_SIZE,
    after_id: UUID | None = None,
) -> list[Product]:
    """
    Return active products belonging to one tenant.

    Products with zero stock are intentionally included.
    Stock availability is handled by recommendation business rules,
    not by the embedding/indexing pipeline.

    Keyset pagination uses Product.id to process large catalogs
    without loading every product into memory at once.
    """

    if not isinstance(tenant_id, UUID):
        raise ValueError("tenant_id must be a UUID")

    if limit < 1 or limit > MAX_INDEX_BATCH_SIZE:
        raise ValueError(
            f"limit must be between 1 and {MAX_INDEX_BATCH_SIZE}"
        )

    if after_id is not None and not isinstance(after_id, UUID):
        raise ValueError("after_id must be a UUID or None")

    statement = select(Product).where(
        Product.tenant_id == tenant_id,
        Product.is_active.is_(True),
    )

    if after_id is not None:
        statement = statement.where(
            Product.id > after_id,
        )

    statement = (
        statement
        .order_by(Product.id.asc())
        .limit(limit)
    )

    return list(db.scalars(statement).all())


def count_indexable_products(
    db: Session,
    tenant_id: UUID,
) -> int:
    """
    Count active products belonging to one tenant.

    The count uses the same eligibility rule as
    list_indexable_products().
    """

    if not isinstance(tenant_id, UUID):
        raise ValueError("tenant_id must be a UUID")

    statement = (
        select(func.count())
        .select_from(Product)
        .where(
            Product.tenant_id == tenant_id,
            Product.is_active.is_(True),
        )
    )

    return db.scalar(statement) or 0
