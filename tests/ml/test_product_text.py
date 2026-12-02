
import pytest

from bamo.ml.feature_engineering.product_text import (
    build_product_text,
    build_products_text,
)


def test_build_product_text():
    product = {
        "title": "Wireless Headphones",
        "description": "Bluetooth noise cancelling headphones",
        "category": "Electronics",
        "subcategory": "Audio",
    }

    result = build_product_text(product)

    assert "Title: Wireless Headphones" in result
    assert "Description: Bluetooth noise cancelling headphones" in result
    assert "Category: Electronics" in result
    assert "Subcategory: Audio" in result


def test_optional_fields_can_be_missing():
    product = {
        "title": "Laptop",
        "description": None,
        "category": None,
        "subcategory": None,
    }

    result = build_product_text(product)

    assert result == "Title: Laptop"


def test_empty_title_raises_error():
    product = {
        "title": " ",
        "description": "Product description",
    }

    with pytest.raises(ValueError):
        build_product_text(product)


def test_none_products_raise_error():
    with pytest.raises(ValueError):
        build_products_text([])


def test_build_multiple_products():
    products = [
        {"title": "Laptop"},
        {"title": "Smartphone"},
    ]

    results = build_products_text(products)

    assert len(results) == 2
    assert results[0] == "Title: Laptop"
    assert results[1] == "Title: Smartphone"


def test_missing_values_are_not_included():
    product = {
        "title": "Coffee",
        "description": None,
        "category": "Food",
        "subcategory": "nan",
    }

    result = build_product_text(product)

    assert "None" not in result
    assert "nan" not in result
