
from decimal import Decimal, InvalidOperation
from typing import Any, Sequence

from examples.demo_store.bamo_client import (
    BamoAPIError,
    BamoClient,
)


PAGE_SIZE = 100

SYNC_FIELDS = (
    "title",
    "description",
    "category",
    "subcategory",
    "price",
    "currency",
    "stock",
    "image_url",
    "is_active",
)


def normalize_product(product: dict[str, Any]) -> dict[str, Any]:
    """Convert an external product into BAMO's product format."""

    external_id = str(product.get("external_id", "")).strip()
    title = str(product.get("title", "")).strip()

    if not external_id:
        raise ValueError("Product external_id is required.")

    if not title:
        raise ValueError("Product title is required.")

    try:
        price = Decimal(str(product["price"])).quantize(
            Decimal("0.01")
        )
    except (KeyError, InvalidOperation, ValueError):
        raise ValueError("Product price must be a valid number.")

    if not price.is_finite() or price < 0:
        raise ValueError("Product price must be non-negative.")

    currency = str(product.get("currency", "")).strip().upper()

    if len(currency) != 3 or not currency.isalpha():
        raise ValueError("Product currency must contain three letters.")

    stock = product.get("stock", 0)

    if isinstance(stock, bool) or not isinstance(stock, int) or stock < 0:
        raise ValueError("Product stock must be a non-negative integer.")

    return {
        "external_id": external_id,
        "title": title,
        "description": product.get("description"),
        "category": product.get("category"),
        "subcategory": product.get("subcategory"),
        "price": format(price, "f"),
        "currency": currency,
        "stock": stock,
        "image_url": product.get("image_url"),
        "is_active": product.get("is_active", True),
    }


def load_existing_products(client: BamoClient) -> dict[str, dict]:
    """Load all existing products belonging to the authenticated tenant."""

    existing: dict[str, dict] = {}
    offset = 0

    while True:
        response = client.list_products(
            limit=PAGE_SIZE,
            offset=offset,
        )

        items = response.get("items")

        if not isinstance(items, list):
            raise BamoAPIError(
                "BAMO returned an invalid product list."
            )

        for product in items:
            external_id = product.get("external_id")

            if not external_id:
                raise BamoAPIError(
                    "BAMO returned a product without an external ID."
                )

            existing[external_id] = product

        total = response.get("total", 0)

        if not isinstance(total, int) or total < 0:
            raise BamoAPIError(
                "BAMO returned an invalid product count."
            )

        offset += len(items)

        if offset >= total or not items:
            break

    return existing


def get_changed_fields(
    external_product: dict[str, Any],
    existing_product: dict[str, Any],
) -> dict[str, Any]:
    """Return only fields whose values differ from BAMO."""

    changed = {}

    for field in SYNC_FIELDS:
        new_value = external_product[field]
        existing_value = existing_product.get(field)

        if field == "price":
            existing_value = format(
                Decimal(str(existing_value)).quantize(
                    Decimal("0.01")
                ),
                "f",
            )

        if new_value != existing_value:
            changed[field] = new_value

    return changed


def sync_catalog(
    client: BamoClient,
    external_products: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """
    Synchronize external products with the authenticated BAMO tenant.

    Products are matched using external_id.
    Unchanged products are skipped.
    """

    normalized_products = []
    seen_ids = set()

    # Validate the complete input before making API changes.
    for product in external_products:
        normalized = normalize_product(product)

        external_id = normalized["external_id"]

        if external_id in seen_ids:
            raise ValueError(
                f"Duplicate external product ID: {external_id}"
            )

        seen_ids.add(external_id)
        normalized_products.append(normalized)

    existing_products = load_existing_products(client)

    results = {
        "created": 0,
        "updated": 0,
        "unchanged": 0,
        "failed": 0,
        "items": [],
    }

    for product in normalized_products:
        external_id = product["external_id"]

        try:
            existing = existing_products.get(external_id)

            if existing is None:
                created = client.create_product(product)

                results["created"] += 1

                results["items"].append({
                    "external_id": external_id,
                    "action": "created",
                    "product_id": created.get("id"),
                })

                continue

            changed_fields = get_changed_fields(
                external_product=product,
                existing_product=existing,
            )

            if not changed_fields:
                results["unchanged"] += 1

                results["items"].append({
                    "external_id": external_id,
                    "action": "unchanged",
                    "product_id": existing.get("id"),
                })

                continue

            updated = client.update_product(
                product_id=existing["id"],
                update_data=changed_fields,
            )

            results["updated"] += 1

            results["items"].append({
                "external_id": external_id,
                "action": "updated",
                "product_id": updated.get("id"),
                "changed_fields": list(changed_fields),
            })

        except BamoAPIError as exc:
            # Authentication, connection and server failures
            # should stop the synchronization rather than be
            # reported as individual product validation errors.
            if (
                exc.status_code is None
                or exc.status_code < 400
                or exc.status_code >= 500
            ):
                raise

            results["failed"] += 1

            results["items"].append({
                "external_id": external_id,
                "action": "failed",
                "error": str(exc),
                "status_code": exc.status_code,
            })

    results["total"] = len(normalized_products)

    return results
