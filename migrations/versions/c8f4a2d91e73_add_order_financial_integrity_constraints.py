"""Add order financial integrity constraints.

Revision ID: c8f4a2d91e73
Revises: b61e7f9a2c40
"""

from alembic import op


revision = "c8f4a2d91e73"
down_revision = "b61e7f9a2c40"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_check_constraint(
        op.f("ck_orders_discount_not_greater_than_subtotal"),
        "orders",
        "discount_total <= subtotal",
    )

    op.create_check_constraint(
        op.f("ck_orders_grand_total_matches_components"),
        "orders",
        (
            "grand_total = "
            "subtotal - discount_total + tax_total + shipping_total"
        ),
    )


def downgrade() -> None:
    op.drop_constraint(
        op.f("ck_orders_grand_total_matches_components"),
        "orders",
        type_="check",
    )

    op.drop_constraint(
        op.f("ck_orders_discount_not_greater_than_subtotal"),
        "orders",
        type_="check",
    )
