
from typing import Any
from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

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


class ProductAlreadyExistsError(Exception):
    """Raised when a tenant already has this external product ID."""


class ProductNotFoundError(Exception):
    """Raised when a product does not exist for the tenant."""


class ProductHasEventsError(Exception):
    """Raised when a product with recorded events cannot be deleted."""


def _enqueue_index_sync(
    db: Session,
    tenant_id: UUID,
    product_id: UUID,
) -> None:
    """
    Add a product synchronization job to the current transaction.

    The job intentionally stores no product foreign key so that
    deletion jobs survive product deletion.
    """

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
    """Create a product and enqueue its index synchronization."""

    external_id = product_data["external_id"]

    existing_product = get_product_by_external_id(
        db=db,
        tenant_id=tenant_id,
        external_id=external_id,
    )

    if existing_product is not None:
        raise ProductAlreadyExistsError(
            f"Product '{external_id}' already exists."
        )

    try:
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

        db.commit()
        db.refresh(product)

        return product

    except IntegrityError as exc:
        db.rollback()

        # Handle a concurrent request creating the same external ID.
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

        # This job has no product foreign key, so it survives deletion.
        _enqueue_index_sync(
            db=db,
            tenant_id=tenant_id,
            product_id=product_id,
        )

        db.commit()

    except IntegrityError as exc:
        db.rollback()

        # The database RESTRICT constraint protects against a concurrent
        # event being recorded after the initial application-level check.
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
