
import json
from io import BytesIO
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

import pytest

from examples.demo_store.bamo_client import (
    BamoAPIError,
    BamoAuthenticationError,
    BamoClient,
    BamoConnectionError,
)



@pytest.fixture
def client():
    return BamoClient(
        base_url="http://localhost:8000/",
        api_key="test-tenant-api-key",
    )


def mock_response(payload):
    return BytesIO(
        json.dumps(payload).encode("utf-8")
    )


def test_create_order_sends_authenticated_post_request(client):
    order_data = {
        "external_id": "DEMO-ORDER-001",
        "status": "paid",
        "currency": "ETB",
        "subtotal": "100.00",
        "discount_total": "0.00",
        "tax_total": "0.00",
        "shipping_total": "0.00",
        "grand_total": "100.00",
        "items": [
            {
                "product_external_id": "STORE-001",
                "quantity": 1,
                "unit_price": "100.00",
                "discount_total": "0.00",
            }
        ],
    }

    expected_response = {
        "id": "order-uuid",
        "external_id": "DEMO-ORDER-001",
        "status": "paid",
    }

    with patch(
        "examples.demo_store.bamo_client.urlopen",
        return_value=mock_response(expected_response),
    ) as mocked_urlopen:
        result = client.create_order(order_data)

    assert result == expected_response

    request = mocked_urlopen.call_args.args[0]

    assert request.get_method() == "POST"
    assert request.full_url == "http://localhost:8000/api/v1/orders/"
    assert request.get_header("X-api-key") == "test-tenant-api-key"
    assert request.get_header("Content-type") == "application/json"
    assert json.loads(request.data.decode("utf-8")) == order_data


def test_get_order_sends_order_uuid_in_path(client):
    expected_response = {
        "id": "order-uuid",
        "external_id": "DEMO-ORDER-001",
    }

    with patch(
        "examples.demo_store.bamo_client.urlopen",
        return_value=mock_response(expected_response),
    ) as mocked_urlopen:
        result = client.get_order("order-uuid")

    assert result == expected_response

    request = mocked_urlopen.call_args.args[0]

    assert request.get_method() == "GET"
    assert request.full_url == (
        "http://localhost:8000/api/v1/orders/order-uuid"
    )


def test_list_orders_sends_pagination_and_status(client):
    expected_response = {
        "items": [],
        "total": 0,
    }

    with patch(
        "examples.demo_store.bamo_client.urlopen",
        return_value=mock_response(expected_response),
    ) as mocked_urlopen:
        result = client.list_orders(
            limit=20,
            offset=10,
            status="paid",
        )

    assert result == expected_response

    request = mocked_urlopen.call_args.args[0]
    parsed_url = urlparse(request.full_url)
    query = parse_qs(parsed_url.query)

    assert request.get_method() == "GET"
    assert parsed_url.path == "/api/v1/orders/"
    assert query == {
        "limit": ["20"],
        "offset": ["10"],
        "status": ["paid"],
    }


def test_list_orders_omits_status_when_not_provided(client):
    with patch(
        "examples.demo_store.bamo_client.urlopen",
        return_value=mock_response({"items": [], "total": 0}),
    ) as mocked_urlopen:
        client.list_orders(limit=10, offset=0)

    request = mocked_urlopen.call_args.args[0]
    query = parse_qs(urlparse(request.full_url).query)

    assert query == {
        "limit": ["10"],
        "offset": ["0"],
    }


def test_rejected_api_key_raises_authentication_error(client):
    from urllib.error import HTTPError

    error_response = BytesIO(
        b'{"detail":"Invalid API key."}'
    )

    error = HTTPError(
        url="http://localhost:8000/api/v1/orders/",
        code=401,
        msg="Unauthorized",
        hdrs=None,
        fp=error_response,
    )

    with patch(
        "examples.demo_store.bamo_client.urlopen",
        side_effect=error,
    ):
        with pytest.raises(BamoAuthenticationError) as exc_info:
            client.create_order({"external_id": "DEMO-ORDER-002"})

    assert exc_info.value.status_code == 401
    assert "Invalid API key" in str(exc_info.value)


def test_api_error_preserves_http_status(client):
    from urllib.error import HTTPError

    error_response = BytesIO(
        b'{"detail":"Invalid order data."}'
    )

    error = HTTPError(
        url="http://localhost:8000/api/v1/orders/",
        code=422,
        msg="Unprocessable Entity",
        hdrs=None,
        fp=error_response,
    )

    with patch(
        "examples.demo_store.bamo_client.urlopen",
        side_effect=error,
    ):
        with pytest.raises(BamoAPIError) as exc_info:
            client.create_order({"external_id": "INVALID"})

    assert exc_info.value.status_code == 422
    assert "Invalid order data" in str(exc_info.value)


def test_connection_failure_raises_connection_error(client):
    from urllib.error import URLError

    with patch(
        "examples.demo_store.bamo_client.urlopen",
        side_effect=URLError("Connection refused"),
    ):
        with pytest.raises(BamoConnectionError):
            client.create_order({"external_id": "DEMO-ORDER-003"})
