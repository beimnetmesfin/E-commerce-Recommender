"""Add per-tenant product catalog quota.

Revision ID: a7c2d9e4f861
Revises: f3a91c7d2e84
"""

from alembic import op
import sqlalchemy as sa


revision = "a7c2d9e4f861"
down_revision = "f3a91c7d2e84"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add a safe default product quota to every tenant."""

    op.add_column(
        "tenants",
        sa.Column(
            "max_products",
            sa.Integer(),
            nullable=False,
            server_default="100000",
        ),
    )

    op.create_check_constraint(
        "ck_tenants_max_products_positive",
        "tenants",
        "max_products > 0",
    )


def downgrade() -> None:
    """Remove the product quota."""

    op.drop_constraint(
        "ck_tenants_max_products_positive",
        "tenants",
        type_="check",
    )

    op.drop_column(
        "tenants",
        "max_products",
    )
