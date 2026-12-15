
from typing import Any, Sequence

from examples.demo_store.bamo_client import (
    BamoClient,
    BamoConnectionError,
)


PAGE_SIZE = 100

ALLOWED_EVENT_TYPES = {
    "view",
    "click",
    "like",
    "add_to_cart",
    "purchase",
}


def load_external_id_map(
    client: BamoClient,
    resource: str,
) -> dict[str, str]:
    """Load external IDs and BAMO UUIDs for a tenant resource."""

    if resource not in {"products", "customers"}:
        raise ValueError("Unsupported BAMO resource.")

    loader = (
        client.list_products
        if resource == "products"
        else client.list_customers
    )

    result = {}
    offset = 0
    total = None

    while total is None or offset < total:
        response = loader(
            limit=PAGE_SIZE,
            offset=offset,
        )

        if not isinstance(response, dict):
            raise BamoConnectionError(
                f"Invalid BAMO {resource} response."
            )

        items = response.get("items")
        response_total = response.get("total")

        if not isinstance(items, list):
            raise BamoConnectionError(
                f"Invalid BAMO {resource} list."
            )

        if (
            isinstance(response_total, bool)
            or not isinstance(response_total, int)
            or response_total < 0
        ):
            raise BamoConnectionError(
                f"Invalid BAMO {resource} total."
            )

        if total is None:
            total = response_total
        elif total != response_total:
            raise BamoConnectionError(
                f"BAMO {resource} count changed during retrieval."
            )

        if not items and offset < total:
            raise BamoConnectionError(
                f"BAMO returned an incomplete {resource} page."
            )

        for item in items:
            if not isinstance(item, dict):
                raise BamoConnectionError(
                    f"Invalid BAMO {resource} record."
                )

            external_id = item.get("external_id")
            bamo_id = item.get("id")

            if (
                not isinstance(external_id, str)
                or not external_id.strip()
                or not isinstance(bamo_id, str)
                or not bamo_id.strip()
            ):
                raise BamoConnectionError(
                    f"A BAMO {resource} record is missing its IDs."
                )

            if external_id in result:
                raise BamoConnectionError(
                    f"Duplicate external ID in BAMO {resource}: "
                    f"{external_id}"
                )

            result[external_id] = bamo_id

        offset += len(items)

    return result


def resolve_demo_events(
    external_events: Sequence[dict[str, Any]],
    product_ids: dict[str, str],
    customer_ids: dict[str, str],
) -> list[dict[str, Any]]:
    """Resolve external product/customer IDs into BAMO UUIDs."""

    if isinstance(external_events, (str, bytes)):
        raise ValueError("Events must be a sequence of records.")

    resolved = []

    for index, event in enumerate(external_events):
        if not isinstance(event, dict):
            raise ValueError(
                f"Event {index} must be a dictionary."
            )

        external_product_id = event.get("external_product_id")
        external_customer_id = event.get("external_customer_id")
        event_type = event.get("event_type")
        session_id = event.get("session_id")
        metadata = event.get("event_metadata", {})

        if (
            not isinstance(external_product_id, str)
            or not external_product_id.strip()
        ):
            raise ValueError(
                f"Event {index} requires an external product ID."
            )

        if external_product_id not in product_ids:
            raise ValueError(
                f"Product {external_product_id} does not exist in BAMO."
            )

        if event_type not in ALLOWED_EVENT_TYPES:
            raise ValueError(
                f"Event {index} has an unsupported event type."
            )

        if external_customer_id is not None:
            if (
                not isinstance(external_customer_id, str)
                or not external_customer_id.strip()
            ):
                raise ValueError(
                    f"Event {index} has an invalid customer ID."
                )

            if external_customer_id not in customer_ids:
                raise ValueError(
                    f"Customer {external_customer_id} does not exist in BAMO."
                )

        if session_id is not None:
            if (
                not isinstance(session_id, str)
                or not session_id.strip()
                or len(session_id) > 150
            ):
                raise ValueError(
                    f"Event {index} has an invalid session ID."
                )

        if not isinstance(metadata, dict):
            raise ValueError(
                f"Event {index} metadata must be a dictionary."
            )

        payload = {
            "product_id": product_ids[external_product_id],
            "event_type": event_type,
            "event_metadata": metadata,
        }

        if external_customer_id is not None:
            payload["customer_id"] = customer_ids[
                external_customer_id
            ]

        if session_id is not None:
            payload["session_id"] = session_id

        resolved.append(payload)

    return resolved


def record_demo_events(
    client: BamoClient,
    external_events: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Resolve and submit Demo Store interactions to BAMO."""

    product_ids = load_external_id_map(
        client=client,
        resource="products",
    )

    customer_ids = load_external_id_map(
        client=client,
        resource="customers",
    )

    # Validate and resolve every event before sending any requests.
    resolved_events = resolve_demo_events(
        external_events=external_events,
        product_ids=product_ids,
        customer_ids=customer_ids,
    )

    created_events = []

    for payload in resolved_events:
        response = client.create_event(payload)

        if not response.get("id"):
            raise BamoConnectionError(
                "BAMO accepted an event but returned no event ID."
            )

        created_events.append(response)

    event_counts = {}

    for event in created_events:
        event_type = event.get("event_type", "unknown")
        event_counts[event_type] = (
            event_counts.get(event_type, 0) + 1
        )

    return {
        "created": len(created_events),
        "event_counts": event_counts,
        "items": created_events,
    }


def load_recent_events(
    client: BamoClient,
    limit: int = 50,
) -> tuple[list[dict[str, Any]], int]:
    """Retrieve recent events from the authenticated tenant."""

    response = client.list_events(
        limit=limit,
        offset=0,
    )

    if not isinstance(response, dict):
        raise BamoConnectionError(
            "BAMO returned an invalid event response."
        )

    items = response.get("items")
    total = response.get("total")

    if not isinstance(items, list):
        raise BamoConnectionError(
            "BAMO returned an invalid event list."
        )

    if (
        isinstance(total, bool)
        or not isinstance(total, int)
        or total < 0
    ):
        raise BamoConnectionError(
            "BAMO returned an invalid event count."
        )

    return items, total
