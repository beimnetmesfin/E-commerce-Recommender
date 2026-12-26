from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from bamo.caching.generation import (
    bump_recommendation_cache_generation,
)
from bamo.catalog.repository import (
    create_product as repository_create_product,
    get_product_by_id,
    get_product_by_external_id,
    list_products as repository_list_products,
    update_product as repository_update_product,
    delete_product as repository_delete_product,
    count_products as repository_count_products,
    product_has_events,
)
from bamo.database.models.index_sync_job import IndexSyncJob
from bamo.database.models.product import Product
from bamo.database.models.tenant import Tenant


class ProductAlreadyExistsError(Exception):
    """Raised when a tenant already has this external product ID."""


class ProductNotFoundError(Exception):
    """Raised when a product does not exist for the tenant."""


class ProductHasEventsError(Exception):
    """Raised when a product with recorded events cannot be deleted."""


class TenantQuotaExceededError(Exception):
    """Raised when a tenant reaches its product catalog quota."""

    def __init__(self, max_products: int) -> None:
        self.max_products = max_products
        super().__init__(
            f"Tenant product quota reached. "
            f"The current catalog limit is {max_products} products."
        )


class TenantNotFoundError(Exception):
    """Raised when the requested tenant does not exist."""


def _enqueue_index_sync(
    db: Session,
    tenant_id: UUID,
    product_id: UUID,
) -> None:
    """Add a product synchronization job to the current transaction."""

    job = IndexSyncJob(
        tenant_id=tenant_id,
        product_id=product_id,
    )

    db.add(job)


def create_product(
    db: Session,
    tenant_id: UUID,
    product_data: dict[str, Any],
) -> Product:
    """Create a product within the tenant quota and enqueue index sync."""

    external_id = product_data["external_id"]

    try:
        # Serialize product creation for this tenant in PostgreSQL.
        # The lock remains held until this transaction commits or rolls back.
        tenant = db.scalar(
            select(Tenant)
            .where(Tenant.id == tenant_id)
            .with_for_update()
        )

        if tenant is None:
            raise TenantNotFoundError("Tenant not found.")

        # Check duplicate IDs before the quota so duplicate handling
        # remains consistent even when the catalog is already full.
        existing_product = get_product_by_external_id(
            db=db,
            tenant_id=tenant_id,
            external_id=external_id,
        )

        if existing_product is not None:
            raise ProductAlreadyExistsError(
                f"Product '{external_id}' already exists."
            )

        current_count = repository_count_products(
            db=db,
            tenant_id=tenant_id,
        )

        if current_count >= tenant.max_products:
            raise TenantQuotaExceededError(
                max_products=tenant.max_products,
            )

        product = repository_create_product(
            db=db,
            tenant_id=tenant_id,
            product_data=product_data,
        )

        _enqueue_index_sync(
            db=db,
            tenant_id=tenant_id,
            product_id=product.id,
        )

        bump_recommendation_cache_generation(
            db=db,
            tenant_id=tenant_id,
        )

        db.commit()
        db.refresh(product)

        return product

    except IntegrityError as exc:
        db.rollback()

        existing_product = get_product_by_external_id(
            db=db,
            tenant_id=tenant_id,
            external_id=external_id,
        )

        if existing_product is not None:
            raise ProductAlreadyExistsError(
                f"Product '{external_id}' already exists."
            ) from exc

        raise

    except Exception:
        db.rollback()
        raise


def get_product(
    db: Session,
    tenant_id: UUID,
    product_id: UUID,
) -> Product:
    """Retrieve a tenant-owned product."""

    product = get_product_by_id(
        db=db,
        tenant_id=tenant_id,
        product_id=product_id,
    )

    if product is None:
        raise ProductNotFoundError("Product not found.")

    return product


def list_products(
    db: Session,
    tenant_id: UUID,
    limit: int = 50,
    offset: int = 0,
    category: str | None = None,
) -> list[Product]:
    """Retrieve a tenant's products with pagination."""

    return repository_list_products(
        db=db,
        tenant_id=tenant_id,
        limit=limit,
        offset=offset,
        category=category,
    )


def update_product(
    db: Session,
    tenant_id: UUID,
    product_id: UUID,
    update_data: dict[str, Any],
) -> Product:
    """Update a product and enqueue its index synchronization."""

    if not update_data:
        raise ValueError("At least one update field is required.")

    try:
        product = repository_update_product(
            db=db,
            tenant_id=tenant_id,
            product_id=product_id,
            update_data=update_data,
        )

        if product is None:
            raise ProductNotFoundError("Product not found.")

        _enqueue_index_sync(
            db=db,
            tenant_id=tenant_id,
            product_id=product.id,
        )

        bump_recommendation_cache_generation(
            db=db,
            tenant_id=tenant_id,
        )

        db.commit()
        db.refresh(product)

        return product

    except Exception:
        db.rollback()
        raise


def delete_product(
    db: Session,
    tenant_id: UUID,
    product_id: UUID,
) -> None:
    """Delete a product and enqueue its index removal."""

    product = get_product_by_id(
        db=db,
        tenant_id=tenant_id,
        product_id=product_id,
    )

    if product is None:
        raise ProductNotFoundError("Product not found.")

    if product_has_events(
        db=db,
        tenant_id=tenant_id,
        product_id=product_id,
    ):
        raise ProductHasEventsError(
            "This product has recorded events and cannot be deleted. "
            "Deactivate it instead."
        )

    try:
        deleted = repository_delete_product(
            db=db,
            tenant_id=tenant_id,
            product_id=product_id,
        )

        if not deleted:
            raise ProductNotFoundError("Product not found.")

        _enqueue_index_sync(
            db=db,
            tenant_id=tenant_id,
            product_id=product_id,
        )

        bump_recommendation_cache_generation(
            db=db,
            tenant_id=tenant_id,
        )

        db.commit()

    except IntegrityError as exc:
        db.rollback()

        if product_has_events(
            db=db,
            tenant_id=tenant_id,
            product_id=product_id,
        ):
            raise ProductHasEventsError(
                "This product has recorded events and cannot be deleted. "
                "Deactivate it instead."
            ) from exc

        raise

    except Exception:
        db.rollback()
        raise


def count_products(
    db: Session,
    tenant_id: UUID,
) -> int:
    """Return the number of products owned by a tenant."""

    return repository_count_products(
        db=db,
        tenant_id=tenant_id,
    )
