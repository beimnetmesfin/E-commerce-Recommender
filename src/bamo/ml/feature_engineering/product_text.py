
from collections.abc import Mapping
from typing import Any


SEMANTIC_FIELDS = (
    "title",
    "description",
    "category",
    "subcategory",
)


def _get_value(product: Any, field: str) -> Any:
    """Read a product field from an ORM object or dictionary."""

    if isinstance(product, Mapping):
        return product.get(field)

    return getattr(product, field, None)


def _clean_value(value: Any) -> str | None:
    """Normalize optional product values."""

    if value is None:
        return None

    text = str(value).strip()

    if not text or text.lower() in {"none", "nan", "null"}:
        return None

    return text


def build_product_text(product: Any) -> str:
    """
    Build a semantic text representation of a BAMO product.

    Supports SQLAlchemy Product objects and dictionaries.
    """

    fields = {
        field: _clean_value(_get_value(product, field))
        for field in SEMANTIC_FIELDS
    }

    if not fields["title"]:
        raise ValueError("Product title is required for embedding.")

    labels = {
        "title": "Title",
        "description": "Description",
        "category": "Category",
        "subcategory": "Subcategory",
    }

    parts = [
        f"{labels[field]}: {value}"
        for field, value in fields.items()
        if value is not None
    ]

    return ". ".join(parts)


def build_products_text(products: list[Any]) -> list[str]:
    """Build semantic text for multiple products."""

    if not products:
        raise ValueError("At least one product is required.")

    return [
        build_product_text(product)
        for product in products
    ]
