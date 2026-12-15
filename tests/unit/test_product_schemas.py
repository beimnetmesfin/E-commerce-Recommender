
import pytest
from pydantic import ValidationError

from bamo.catalog.schemas import (
    MAX_PRODUCT_DESCRIPTION_LENGTH,
    MAX_PRODUCT_IMAGE_URL_LENGTH,
    ProductCreateRequest,
    ProductUpdateRequest,
)


def valid_product_data():
    return {
        "external_id": "SKU-001",
        "title": "Test Product",
        "description": "A test product",
        "category": "Electronics",
        "subcategory": "Accessories",
        "price": "100.50",
        "currency": "ETB",
        "stock": 20,
    }


def test_create_product_with_valid_data():
    product = ProductCreateRequest(**valid_product_data())

    assert product.external_id == "SKU-001"
    assert product.title == "Test Product"
    assert str(product.price) == "100.50"
    assert product.currency == "ETB"
    assert product.stock == 20


def test_create_product_normalizes_currency():
    data = valid_product_data()
    data["currency"] = "etb"

    product = ProductCreateRequest(**data)

    assert product.currency == "ETB"


def test_create_product_rejects_negative_price():
    data = valid_product_data()
    data["price"] = "-10.00"

    with pytest.raises(ValidationError):
        ProductCreateRequest(**data)


def test_create_product_rejects_negative_stock():
    data = valid_product_data()
    data["stock"] = -5

    with pytest.raises(ValidationError):
        ProductCreateRequest(**data)


def test_create_product_requires_external_id():
    data = valid_product_data()
    del data["external_id"]

    with pytest.raises(ValidationError):
        ProductCreateRequest(**data)


def test_create_product_rejects_tenant_id():
    data = valid_product_data()
    data["tenant_id"] = "00000000-0000-0000-0000-000000000001"

    with pytest.raises(ValidationError):
        ProductCreateRequest(**data)


def test_create_product_rejects_unexpected_fields():
    data = valid_product_data()
    data["unknown_field"] = "unexpected"

    with pytest.raises(ValidationError):
        ProductCreateRequest(**data)


def test_update_product_accepts_partial_data():
    product = ProductUpdateRequest(
        price="250.00",
        stock=15,
    )

    assert product.price == 250
    assert product.stock == 15
    assert product.model_fields_set == {"price", "stock"}


def test_update_product_rejects_empty_data():
    with pytest.raises(ValidationError):
        ProductUpdateRequest()


def test_update_product_rejects_null_title():
    with pytest.raises(ValidationError):
        ProductUpdateRequest(title=None)


def test_update_product_rejects_negative_price():
    with pytest.raises(ValidationError):
        ProductUpdateRequest(price="-10.00")


def test_update_product_rejects_tenant_id():
    with pytest.raises(ValidationError):
        ProductUpdateRequest(
            title="Updated Product",
            tenant_id="00000000-0000-0000-0000-000000000001",
        )


def test_update_product_rejects_unexpected_fields():
    with pytest.raises(ValidationError):
        ProductUpdateRequest(
            title="Updated Product",
            unknown_field="unexpected",
        )


# Product description and image URL length boundary tests


@pytest.mark.parametrize(
    ("field", "maximum"),
    [
        ("description", MAX_PRODUCT_DESCRIPTION_LENGTH),
        ("image_url", MAX_PRODUCT_IMAGE_URL_LENGTH),
    ],
)
def test_create_product_accepts_maximum_field_lengths(field, maximum):
    data = valid_product_data()
    data[field] = "x" * maximum

    product = ProductCreateRequest(**data)

    assert len(getattr(product, field)) == maximum


@pytest.mark.parametrize(
    ("field", "maximum"),
    [
        ("description", MAX_PRODUCT_DESCRIPTION_LENGTH),
        ("image_url", MAX_PRODUCT_IMAGE_URL_LENGTH),
    ],
)
def test_create_product_rejects_field_lengths_over_limit(field, maximum):
    data = valid_product_data()
    data[field] = "x" * (maximum + 1)

    with pytest.raises(ValidationError):
        ProductCreateRequest(**data)


@pytest.mark.parametrize(
    ("field", "maximum"),
    [
        ("description", MAX_PRODUCT_DESCRIPTION_LENGTH),
        ("image_url", MAX_PRODUCT_IMAGE_URL_LENGTH),
    ],
)
def test_update_product_accepts_maximum_field_lengths(field, maximum):
    product = ProductUpdateRequest(**{field: "x" * maximum})

    assert len(getattr(product, field)) == maximum


@pytest.mark.parametrize(
    ("field", "maximum"),
    [
        ("description", MAX_PRODUCT_DESCRIPTION_LENGTH),
        ("image_url", MAX_PRODUCT_IMAGE_URL_LENGTH),
    ],
)
def test_update_product_rejects_field_lengths_over_limit(field, maximum):
    with pytest.raises(ValidationError):
        ProductUpdateRequest(**{field: "x" * (maximum + 1)})


@pytest.mark.parametrize("field", ["description", "image_url"])
def test_create_product_accepts_none_for_optional_fields(field):
    data = valid_product_data()
    data[field] = None

    product = ProductCreateRequest(**data)

    assert getattr(product, field) is None


@pytest.mark.parametrize("field", ["description", "image_url"])
def test_update_product_accepts_none_for_optional_fields(field):
    product = ProductUpdateRequest(**{field: None})

    assert getattr(product, field) is None
