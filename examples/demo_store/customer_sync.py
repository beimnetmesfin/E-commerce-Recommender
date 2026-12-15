
from typing import Any, Sequence

from examples.demo_store.bamo_client import (
    BamoAPIError,
    BamoAuthenticationError,
    BamoClient,
    BamoConnectionError,
)


PAGE_SIZE = 100

SYNC_FIELDS = (
    "email",
    "display_name",
)


def normalize_customer(customer: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize one external customer record."""

    if not isinstance(customer, dict):
        raise ValueError("Each customer must be a dictionary.")

    external_id = customer.get("external_id")

    if not isinstance(external_id, str) or not external_id.strip():
        raise ValueError(
            "Customer external_id must be a non-empty string."
        )

    normalized = {
        "external_id": external_id.strip(),
    }

    for field in SYNC_FIELDS:
        value = customer.get(field)

        if value is not None and not isinstance(value, str):
            raise ValueError(
                f"Customer {field} must be a string or None."
            )

        normalized[field] = value.strip() or None if value else None

    return normalized


def load_existing_customers(
    client: BamoClient,
) -> dict[str, dict[str, Any]]:
    """Load all customers belonging to the authenticated tenant."""

    existing: dict[str, dict[str, Any]] = {}
    offset = 0
    total = None

    while total is None or offset < total:
        response = client.list_customers(
            limit=PAGE_SIZE,
            offset=offset,
        )

        if not isinstance(response, dict):
            raise BamoConnectionError(
                "BAMO returned an invalid customer response."
            )

        customers = response.get("items")
        response_total = response.get("total")

        if not isinstance(customers, list):
            raise BamoConnectionError(
                "BAMO returned an invalid customer list."
            )

        if (
            not isinstance(response_total, int)
            or isinstance(response_total, bool)
            or response_total < 0
        ):
            raise BamoConnectionError(
                "BAMO returned an invalid customer count."
            )

        if total is None:
            total = response_total
        elif response_total != total:
            raise BamoConnectionError(
                "Customer count changed during pagination. "
                "Retry synchronization."
            )

        for customer in customers:
            if not isinstance(customer, dict):
                raise BamoConnectionError(
                    "BAMO returned an invalid customer record."
                )

            external_id = customer.get("external_id")

            if not isinstance(external_id, str):
                raise BamoConnectionError(
                    "A BAMO customer is missing its external ID."
                )

            existing[external_id] = customer

        if not customers:
            if offset < total:
                raise BamoConnectionError(
                    "BAMO returned an incomplete customer page."
                )
            break

        offset += len(customers)

    return existing


def get_changed_fields(
    external_customer: dict[str, Any],
    existing_customer: dict[str, Any],
) -> dict[str, Any]:
    """Return only fields that differ from the BAMO customer."""

    changed = {}

    for field in SYNC_FIELDS:
        external_value = external_customer.get(field)
        existing_value = existing_customer.get(field)

        if external_value != existing_value:
            changed[field] = external_value

    return changed


def sync_customers(
    client: BamoClient,
    external_customers: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Synchronize external customers with the authenticated BAMO tenant."""

    if isinstance(external_customers, (str, bytes)):
        raise ValueError(
            "External customers must be a sequence of customer records."
        )

    normalized_customers = [
        normalize_customer(customer)
        for customer in external_customers
    ]

    external_ids = [
        customer["external_id"]
        for customer in normalized_customers
    ]

    if len(external_ids) != len(set(external_ids)):
        raise ValueError(
            "Duplicate external customer IDs were provided."
        )

    existing_customers = load_existing_customers(client)

    summary = {
        "created": 0,
        "updated": 0,
        "unchanged": 0,
        "failed": 0,
        "items": [],
        "total": len(normalized_customers),
    }

    for customer in normalized_customers:
        external_id = customer["external_id"]
        existing = existing_customers.get(external_id)

        try:
            if existing is None:
                result = client.create_customer(customer)

                customer_id = result.get("id")

                if not customer_id:
                    raise BamoConnectionError(
                        "BAMO created a customer but returned no ID."
                    )

                summary["created"] += 1

                summary["items"].append({
                    "external_id": external_id,
                    "action": "created",
                    "customer_id": customer_id,
                })

                continue

            customer_id = existing.get("id")

            if not customer_id:
                raise BamoConnectionError(
                    "An existing BAMO customer has no ID."
                )

            changes = get_changed_fields(
                external_customer=customer,
                existing_customer=existing,
            )

            if not changes:
                summary["unchanged"] += 1

                summary["items"].append({
                    "external_id": external_id,
                    "action": "unchanged",
                    "customer_id": customer_id,
                })

                continue

            client.update_customer(
                customer_id=customer_id,
                update_data=changes,
            )

            summary["updated"] += 1

            summary["items"].append({
                "external_id": external_id,
                "action": "updated",
                "customer_id": customer_id,
                "changed_fields": list(changes),
            })

        except BamoAuthenticationError:
            raise

        except BamoConnectionError:
            raise

        except BamoAPIError as exc:
            if exc.status_code is None or (
                exc.status_code >= 500
                or exc.status_code == 429
            ):
                raise

            summary["failed"] += 1

            summary["items"].append({
                "external_id": external_id,
                "action": "failed",
                "error": str(exc),
                "status_code": exc.status_code,
            })

    return summary
