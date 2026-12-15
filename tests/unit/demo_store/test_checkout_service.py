
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from examples.demo_store.checkout_service import (
    CheckoutValidationError,
    build_demo_order_payload,
)


NOW = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def products():
    return [
        {
            "external_id": "STORE-001",
            "title": "Wireless Headphones",
            "price": "89.99",
            "currency": "USD",
            "stock": 25,
            "is_active": True,
        },
        {
            "external_id": "STORE-002",
            "title": "Smart Watch",
            "price": "129.99",
            "currency": "USD",
            "stock": 15,
            "is_active": True,
        },
    ]


@pytest.fixture
def customers():
    return [
        {
            "external_id": "CUSTOMER-001",
            "display_name": "Demo Customer One",
            "is_active": True,
        }
    ]


def test_builds_pending_order_with_correct_totals(products, customers):
    result = build_demo_order_payload(
        products=products,
        customers=customers,
        quantities={
            "STORE-001": "2",
            "STORE-002": "1",
        },
        customer_external_id="CUSTOMER-001",
        now=NOW,
    )

    assert result["status"] == "pending"
    assert result["customer_external_id"] == "CUSTOMER-001"
    assert result["currency"] == "USD"
    assert Decimal(result["subtotal"]) == Decimal("309.97")
    assert Decimal(result["grand_total"]) == Decimal("309.97")
    assert len(result["items"]) == 2
    assert "paid_at" not in result


def test_builds_explicit_simulated_paid_order(products, customers):
    result = build_demo_order_payload(
        products=products,
        customers=customers,
        quantities={"STORE-001": "1"},
        customer_external_id="CUSTOMER-001",
        simulate_paid=True,
        now=NOW,
    )

    assert result["status"] == "paid"
    assert result["paid_at"] == NOW.isoformat()


def test_builds_guest_order(products, customers):
    result = build_demo_order_payload(
        products=products,
        customers=customers,
        quantities={"STORE-001": "1"},
        now=NOW,
    )

    assert result["customer_external_id"] is None


def test_generates_unique_external_order_ids(products, customers):
    arguments = {
        "products": products,
        "customers": customers,
        "quantities": {"STORE-001": "1"},
        "now": NOW,
    }

    first = build_demo_order_payload(**arguments)
    second = build_demo_order_payload(**arguments)

    assert first["external_id"] != second["external_id"]


def test_rejects_empty_cart(products, customers):
    with pytest.raises(CheckoutValidationError):
        build_demo_order_payload(
            products, customers, {}, now=NOW
        )


def test_rejects_inactive_product(products, customers):
    products[0]["is_active"] = False

    with pytest.raises(CheckoutValidationError):
        build_demo_order_payload(
            products,
            customers,
            {"STORE-001": "1"},
            now=NOW,
        )


def test_rejects_insufficient_stock(products, customers):
    with pytest.raises(CheckoutValidationError):
        build_demo_order_payload(
            products,
            customers,
            {"STORE-001": "26"},
            now=NOW,
        )


def test_rejects_unknown_product(products, customers):
    with pytest.raises(CheckoutValidationError):
        build_demo_order_payload(
            products,
            customers,
            {"UNKNOWN": "1"},
            now=NOW,
        )


def test_rejects_invalid_quantity(products, customers):
    with pytest.raises(CheckoutValidationError):
        build_demo_order_payload(
            products,
            customers,
            {"STORE-001": "1.5"},
            now=NOW,
        )


def test_rejects_unavailable_customer(products, customers):
    with pytest.raises(CheckoutValidationError):
        build_demo_order_payload(
            products,
            customers,
            {"STORE-001": "1"},
            customer_external_id="CUSTOMER-999",
            now=NOW,
        )


def test_rejects_mixed_currencies(products, customers):
    products[1]["currency"] = "EUR"

    with pytest.raises(CheckoutValidationError):
        build_demo_order_payload(
            products,
            customers,
            {
                "STORE-001": "1",
                "STORE-002": "1",
            },
            now=NOW,
        )


def test_rejects_naive_datetime(products, customers):
    with pytest.raises(CheckoutValidationError):
        build_demo_order_payload(
            products,
            customers,
            {"STORE-001": "1"},
            now=datetime(2026, 12, 9, 12, 0),
        )


def test_order_item_price_comes_from_catalog(products, customers):
    result = build_demo_order_payload(
        products,
        customers,
        {"STORE-001": "1"},
        now=NOW,
    )

    assert result["items"][0]["unit_price"] == "89.99"
