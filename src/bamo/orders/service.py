from typing import Any
from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from bamo.caching.generation import (
    bump_recommendation_cache_generation,
)
from bamo.database.models.order import Order
from bamo.orders.repository import (
    count_orders as repository_count_orders,
    create_order as repository_create_order,
    get_customer_by_external_id,
    get_order_by_external_id,
    get_order_by_id,
    get_products_by_external_ids,
    list_orders as repository_list_orders,
)


class OrderAlreadyExistsError(Exception):
    """Raised when an order with the same external ID already exists."""


class OrderNotFoundError(Exception):
    """Raised when an order cannot be found for the tenant."""


class OrderCustomerNotFoundError(Exception):
    """Raised when the supplied customer does not belong to the tenant."""


class OrderProductNotFoundError(Exception):
    """Raised when one or more products do not belong to the tenant."""

    def __init__(self, external_ids: list[str]) -> None:
        self.external_ids = external_ids
        message = (
            "The following products were not found for this tenant: "
            + ", ".join(external_ids)
        )
        super().__init__(message)


def create_order(
    db: Session,
    tenant_id: UUID,
    order_data: dict[str, Any],
) -> Order:
    """Create an order and its line items atomically."""

    external_id = order_data["external_id"]

    existing_order = get_order_by_external_id(
        db,
        tenant_id,
        external_id,
    )

    if existing_order is not None:
        raise OrderAlreadyExistsError(
            f"Order '{external_id}' already exists."
        )

    try:
        customer_id = None
        customer_external_id = order_data.get("customer_external_id")

        if customer_external_id is not None:
            customer = get_customer_by_external_id(
                db,
                tenant_id,
                customer_external_id,
            )

            if customer is None:
                raise OrderCustomerNotFoundError(
                    f"Customer '{customer_external_id}' was not found "
                    "for this tenant."
                )

            customer_id = customer.id

        items = order_data["items"]

        product_external_ids = {
            item["product_external_id"]
            for item in items
        }

        resolved_products = get_products_by_external_ids(
            db,
            tenant_id,
            product_external_ids,
        )

        missing_product_ids = sorted(
            product_external_ids - set(resolved_products.keys())
        )

        if missing_product_ids:
            raise OrderProductNotFoundError(missing_product_ids)

        order = repository_create_order(
            db=db,
            tenant_id=tenant_id,
            order_data=order_data,
            customer_id=customer_id,
            resolved_products=resolved_products,
        )

        bump_recommendation_cache_generation(
            db=db,
            tenant_id=tenant_id,
        )

        db.commit()

        saved_order = get_order_by_id(
            db,
            tenant_id,
            order.id,
        )

        if saved_order is None:
            raise OrderNotFoundError(
                "The order was created but could not be retrieved."
            )

        return saved_order

    except IntegrityError as exc:
        db.rollback()

        existing_order = get_order_by_external_id(
            db,
            tenant_id,
            external_id,
        )

        if existing_order is not None:
            raise OrderAlreadyExistsError(
                f"Order '{external_id}' already exists."
            ) from exc

        raise

    except Exception:
        db.rollback()
        raise


def get_order(
    db: Session,
    tenant_id: UUID,
    order_id: UUID,
) -> Order:
    """Retrieve an order belonging to the specified tenant."""

    order = get_order_by_id(
        db,
        tenant_id,
        order_id,
    )

    if order is None:
        raise OrderNotFoundError(
            f"Order '{order_id}' was not found."
        )

    return order


def list_orders(
    db: Session,
    tenant_id: UUID,
    limit: int = 50,
    offset: int = 0,
    status: str | None = None,
) -> list[Order]:
    """List orders belonging to a tenant."""

    return repository_list_orders(
        db=db,
        tenant_id=tenant_id,
        limit=limit,
        offset=offset,
        status=status,
    )


def count_orders(
    db: Session,
    tenant_id: UUID,
    status: str | None = None,
) -> int:
    """Count orders belonging to a tenant."""

    return repository_count_orders(
        db=db,
        tenant_id=tenant_id,
        status=status,
    )