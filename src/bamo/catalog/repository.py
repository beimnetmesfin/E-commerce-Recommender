
from typing import Any
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from bamo.database.models.event import Event
from bamo.database.models.product import Product


# Fields that a tenant is allowed to change.
PRODUCT_UPDATE_FIELDS = {
    "title",
    "description",
    "category",
    "subcategory",
    "price",
    "currency",
    "stock",
    "image_url",
    "is_active",
}

# Fields accepted when creating a product.
PRODUCT_CREATE_FIELDS = {
    "external_id",
    "title",
    "description",
    "category",
    "subcategory",
    "price",
    "currency",
    "stock",
    "image_url",
    "is_active",
}


def create_product(
    db: Session,
    tenant_id: UUID,
    product_data: dict[str, Any],
) -> Product:
    """Add a product belonging to a specific tenant."""

    safe_data = {
        key: value
        for key, value in product_data.items()
        if key in PRODUCT_CREATE_FIELDS
    }

    product = Product(
        tenant_id=tenant_id,
        **safe_data,
    )

    db.add(product)
    db.flush()

    return product


def get_product_by_id(
    db: Session,
    tenant_id: UUID,
    product_id: UUID,
) -> Product | None:
    """Find a product belonging to a specific tenant."""

    statement = select(Product).where(
        Product.id == product_id,
        Product.tenant_id == tenant_id,
    )

    return db.scalar(statement)


def get_product_by_external_id(
    db: Session,
    tenant_id: UUID,
    external_id: str,
) -> Product | None:
    """Find a tenant's product using its external ID."""

    statement = select(Product).where(
        Product.tenant_id == tenant_id,
        Product.external_id == external_id,
    )

    return db.scalar(statement)


def product_has_events(
    db: Session,
    tenant_id: UUID,
    product_id: UUID,
) -> bool:
    """Check whether a tenant's product has recorded events."""

    statement = (
        select(Event.id)
        .where(
            Event.tenant_id == tenant_id,
            Event.product_id == product_id,
        )
        .limit(1)
    )

    return db.scalar(statement) is not None


def list_products(
    db: Session,
    tenant_id: UUID,
    limit: int = 50,
    offset: int = 0,
    category: str | None = None,
) -> list[Product]:
    """Return products belonging to a tenant."""

    statement = select(Product).where(
        Product.tenant_id == tenant_id,
    )

    if category is not None:
        statement = statement.where(
            Product.category == category,
        )

    statement = (
        statement
        .order_by(Product.created_at.desc())
        .limit(limit)
        .offset(offset)
    )

    return list(db.scalars(statement).all())


def update_product(
    db: Session,
    tenant_id: UUID,
    product_id: UUID,
    update_data: dict[str, Any],
) -> Product | None:
    """Update a product only if it belongs to the tenant."""

    product = get_product_by_id(
        db=db,
        tenant_id=tenant_id,
        product_id=product_id,
    )

    if product is None:
        return None

    for field, value in update_data.items():
        if field in PRODUCT_UPDATE_FIELDS:
            setattr(product, field, value)

    db.flush()

    return product


def delete_product(
    db: Session,
    tenant_id: UUID,
    product_id: UUID,
) -> bool:
    """Delete a product only if it belongs to the tenant."""

    product = get_product_by_id(
        db=db,
        tenant_id=tenant_id,
        product_id=product_id,
    )

    if product is None:
        return False

    db.delete(product)
    db.flush()

    return True


def count_products(
    db: Session,
    tenant_id: UUID,
) -> int:
    """Count products belonging to a tenant."""

    statement = (
        select(func.count())
        .select_from(Product)
        .where(Product.tenant_id == tenant_id)
    )

    return db.scalar(statement) or 0


def list_active_products(
    db: Session,
    tenant_id: UUID,
    limit: int = 50,
    offset: int = 0,
    exclude_product_ids: set[UUID] | None = None,
) -> list[Product]:
    """
    Return active products belonging to a specific tenant.

    Products are ordered by creation time descending,
    then product ID ascending for deterministic results.

    Optionally exclude products already returned by another
    candidate-generation source.
    """

    if not isinstance(tenant_id, UUID):
        raise ValueError("Invalid tenant ID.")

    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or not 1 <= limit <= 100
    ):
        raise ValueError("Limit must be between 1 and 100.")

    if (
        isinstance(offset, bool)
        or not isinstance(offset, int)
        or offset < 0
    ):
        raise ValueError("Offset must be a non-negative integer.")

    if exclude_product_ids is not None:
        if not isinstance(exclude_product_ids, set):
            raise ValueError("Excluded product IDs must be a set.")

        if any(
            not isinstance(product_id, UUID)
            for product_id in exclude_product_ids
        ):
            raise ValueError("Invalid excluded product ID.")

    statement = select(Product).where(
        Product.tenant_id == tenant_id,
        Product.is_active.is_(True),
    )

    if exclude_product_ids:
        statement = statement.where(
            Product.id.not_in(exclude_product_ids)
        )

    statement = (
        statement
        .order_by(
            Product.created_at.desc(),
            Product.id.asc(),
        )
        .limit(limit)
        .offset(offset)
    )

    return list(db.scalars(statement).all())
