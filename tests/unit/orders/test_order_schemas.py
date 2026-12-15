
from datetime import datetime, timezone
from decimal import Decimal

import pytest
from pydantic import ValidationError

from bamo.orders.schemas import (
    OrderCreateRequest,
    OrderItemCreateRequest,
)


def valid_order_payload():
    return {
        "external_id": "ORDER-001",
        "customer_external_id": "CUSTOMER-001",
        "status": "pending",
        "currency": "USD",
        "subtotal": "50.00",
        "discount_total": "0.00",
        "tax_total": "0.00",
        "shipping_total": "0.00",
        "grand_total": "50.00",
        "ordered_at": datetime.now(timezone.utc).isoformat(),
        "items": [
            {
                "product_external_id": "PRODUCT-001",
                "sku": "SKU-001",
                "quantity": 1,
                "unit_price": "20.00",
                "discount_total": "0.00",
            },
            {
                "product_external_id": "PRODUCT-002",
                "sku": "SKU-002",
                "quantity": 1,
                "unit_price": "30.00",
                "discount_total": "0.00",
            },
        ],
    }


def test_order_discount_equal_to_subtotal_is_valid():
    payload = valid_order_payload()

    payload["discount_total"] = "50.00"
    payload["grand_total"] = "0.00"

    payload["items"][0]["discount_total"] = "20.00"
    payload["items"][1]["discount_total"] = "30.00"

    order = OrderCreateRequest.model_validate(payload)

    assert order.subtotal == Decimal("50.00")
    assert order.discount_total == Decimal("50.00")
    assert order.grand_total == Decimal("0.00")


def test_zero_value_order_is_valid():
    payload = valid_order_payload()

    payload["subtotal"] = "0.00"
    payload["discount_total"] = "0.00"
    payload["tax_total"] = "0.00"
    payload["shipping_total"] = "0.00"
    payload["grand_total"] = "0.00"

    for item in payload["items"]:
        item["unit_price"] = "0.00"
        item["discount_total"] = "0.00"

    order = OrderCreateRequest.model_validate(payload)

    assert order.subtotal == Decimal("0.00")
    assert order.grand_total == Decimal("0.00")


def test_item_discount_equal_to_line_total_is_valid():
    item = OrderItemCreateRequest.model_validate(
        {
            "product_external_id": "PRODUCT-001",
            "quantity": 2,
            "unit_price": "25.00",
            "discount_total": "50.00",
        }
    )

    assert item.discount_total == Decimal("50.00")


def test_item_discount_exceeding_line_total_is_rejected():
    with pytest.raises(ValidationError):
        OrderItemCreateRequest.model_validate(
            {
                "product_external_id": "PRODUCT-001",
                "quantity": 2,
                "unit_price": "25.00",
                "discount_total": "50.01",
            }
        )


def test_subtotal_must_equal_sum_of_item_line_totals():
    payload = valid_order_payload()
    payload["subtotal"] = "49.99"
    payload["grand_total"] = "49.99"

    with pytest.raises(ValidationError):
        OrderCreateRequest.model_validate(payload)


def test_maximum_item_quantity_is_valid():
    item = OrderItemCreateRequest.model_validate(
        {
            "product_external_id": "PRODUCT-001",
            "quantity": 1000000,
            "unit_price": "0.00",
            "discount_total": "0.00",
        }
    )

    assert item.quantity == 1000000


def test_item_quantity_above_maximum_is_rejected():
    with pytest.raises(ValidationError):
        OrderItemCreateRequest.model_validate(
            {
                "product_external_id": "PRODUCT-001",
                "quantity": 1000001,
                "unit_price": "0.00",
                "discount_total": "0.00",
            }
        )


def test_order_with_500_items_is_valid():
    payload = valid_order_payload()

    payload["items"] = [
        {
            "product_external_id": f"PRODUCT-{index:03d}",
            "quantity": 1,
            "unit_price": "0.00",
            "discount_total": "0.00",
        }
        for index in range(500)
    ]

    payload["subtotal"] = "0.00"
    payload["discount_total"] = "0.00"
    payload["grand_total"] = "0.00"

    order = OrderCreateRequest.model_validate(payload)

    assert len(order.items) == 500


def test_order_with_more_than_500_items_is_rejected():
    payload = valid_order_payload()

    payload["items"] = [
        {
            "product_external_id": f"PRODUCT-{index:03d}",
            "quantity": 1,
            "unit_price": "0.00",
            "discount_total": "0.00",
        }
        for index in range(501)
    ]

    payload["subtotal"] = "0.00"
    payload["discount_total"] = "0.00"
    payload["grand_total"] = "0.00"

    with pytest.raises(ValidationError):
        OrderCreateRequest.model_validate(payload)


@pytest.mark.parametrize(
    "field",
    ["ordered_at", "paid_at", "cancelled_at"],
)
def test_timezone_naive_timestamps_are_rejected(field):
    payload = valid_order_payload()

    if field == "paid_at":
        payload["status"] = "paid"
    elif field == "cancelled_at":
        payload["status"] = "cancelled"

    payload[field] = "2026-12-14T12:00:00"

    with pytest.raises(ValidationError):
        OrderCreateRequest.model_validate(payload)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("external_id", "X" * 151),
        ("customer_external_id", "X" * 151),
    ],
)
def test_order_external_identifiers_above_maximum_are_rejected(
    field,
    value,
):
    payload = valid_order_payload()
    payload[field] = value

    with pytest.raises(ValidationError):
        OrderCreateRequest.model_validate(payload)


def test_product_external_id_above_maximum_is_rejected():
    with pytest.raises(ValidationError):
        OrderItemCreateRequest.model_validate(
            {
                "product_external_id": "X" * 151,
                "quantity": 1,
                "unit_price": "10.00",
            }
        )


def test_tenant_id_cannot_be_supplied_in_order_request():
    payload = valid_order_payload()
    payload["tenant_id"] = "00000000-0000-0000-0000-000000000001"

    with pytest.raises(ValidationError):
        OrderCreateRequest.model_validate(payload)


def test_tenant_id_cannot_be_supplied_in_order_item():
    payload = valid_order_payload()

    payload["items"][0]["tenant_id"] = (
        "00000000-0000-0000-0000-000000000001"
    )

    with pytest.raises(ValidationError):
        OrderCreateRequest.model_validate(payload)
