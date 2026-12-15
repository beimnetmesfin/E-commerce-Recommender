
"""Validated demo checkout and BAMO order payload construction."""

from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from uuid import uuid4


CENT = Decimal("0.01")
ZERO = Decimal("0.00")


class CheckoutValidationError(ValueError):
    """Raised when a demo checkout request is invalid."""


def _money(value) -> Decimal:
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise CheckoutValidationError(
            "A product has an invalid price."
        ) from exc

    if not amount.is_finite() or amount < ZERO:
        raise CheckoutValidationError(
            "A product has an invalid price."
        )

    amount = amount.quantize(CENT)

    if amount != Decimal(str(value)):
        raise CheckoutValidationError(
            "Product prices must have at most two decimal places."
        )

    return amount


def build_demo_order_payload(
    products: list[dict],
    customers: list[dict],
    quantities: dict[str, str],
    customer_external_id: str | None = None,
    simulate_paid: bool = False,
    now: datetime | None = None,
) -> dict:
    """Validate a cart and build an order accepted by the BAMO API.

    Prices and product details must come from the authenticated
    BAMO catalog response, never from browser-submitted values.
    """

    if not isinstance(products, list):
        raise CheckoutValidationError("Invalid product catalog.")

    if not isinstance(customers, list):
        raise CheckoutValidationError("Invalid customer directory.")

    if not isinstance(quantities, dict):
        raise CheckoutValidationError("Invalid checkout quantities.")

    product_map = {}

    for product in products:
        external_id = str(product.get("external_id", "")).strip()

        if external_id:
            if external_id in product_map:
                raise CheckoutValidationError(
                    "The product catalog contains duplicate external IDs."
                )

            product_map[external_id] = product

    selected_items = []

    for external_id, raw_quantity in quantities.items():
        external_id = str(external_id).strip()

        if not external_id:
            continue

        raw_quantity = str(raw_quantity).strip()

        if not raw_quantity or raw_quantity == "0":
            continue

        try:
            quantity = int(raw_quantity)
        except (TypeError, ValueError) as exc:
            raise CheckoutValidationError(
                "Product quantities must be whole numbers."
            ) from exc

        if quantity <= 0:
            raise CheckoutValidationError(
                "Selected product quantities must be positive."
            )

        if quantity > 1_000_000:
            raise CheckoutValidationError(
                "The requested quantity is too large."
            )

        product = product_map.get(external_id)

        if product is None:
            raise CheckoutValidationError(
                "A selected product was not found in the BAMO catalog."
            )

        if product.get("is_active") is not True:
            raise CheckoutValidationError(
                f"{product.get('title', external_id)} is not available."
            )

        try:
            stock = int(product.get("stock", 0))
        except (TypeError, ValueError) as exc:
            raise CheckoutValidationError(
                "A product has invalid stock information."
            ) from exc

        if stock < 0 or quantity > stock:
            raise CheckoutValidationError(
                f"Insufficient stock for {product.get('title', external_id)}."
            )

        price = _money(product.get("price"))

        selected_items.append(
            {
                "product_external_id": external_id,
                "quantity": quantity,
                "unit_price": price,
                "line_total": price * quantity,
            }
        )

    if not selected_items:
        raise CheckoutValidationError(
            "Select at least one product before checkout."
        )

    currencies = {
        str(product_map[item["product_external_id"]].get("currency", ""))
        .strip()
        .upper()
        for item in selected_items
    }

    if len(currencies) != 1:
        raise CheckoutValidationError(
            "All products in one order must use the same currency."
        )

    currency = currencies.pop()

    if len(currency) != 3 or not currency.isalpha():
        raise CheckoutValidationError(
            "The product catalog contains an invalid currency."
        )

    customer_external_id = (
        str(customer_external_id).strip()
        if customer_external_id
        else None
    )

    if customer_external_id:
        customer = next(
            (
                item
                for item in customers
                if str(item.get("external_id", "")).strip()
                == customer_external_id
            ),
            None,
        )

        if customer is None or customer.get("is_active") is not True:
            raise CheckoutValidationError(
                "The selected customer is unavailable."
            )

    subtotal = sum(
        (item["line_total"] for item in selected_items),
        ZERO,
    )

    timestamp = now or datetime.now(timezone.utc)

    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise CheckoutValidationError(
            "Checkout timestamps must include a timezone."
        )

    timestamp_text = timestamp.isoformat()

    order_payload = {
        "external_id": f"DEMO-{uuid4().hex.upper()}",
        "customer_external_id": customer_external_id,
        "status": "paid" if simulate_paid else "pending",
        "currency": currency,
        "subtotal": str(subtotal),
        "discount_total": "0.00",
        "tax_total": "0.00",
        "shipping_total": "0.00",
        "grand_total": str(subtotal),
        "ordered_at": timestamp_text,
        "items": [
            {
                "product_external_id": item["product_external_id"],
                "quantity": item["quantity"],
                "unit_price": str(item["unit_price"]),
                "discount_total": "0.00",
            }
            for item in selected_items
        ],
    }

    if simulate_paid:
        order_payload["paid_at"] = timestamp_text

    return order_payload
