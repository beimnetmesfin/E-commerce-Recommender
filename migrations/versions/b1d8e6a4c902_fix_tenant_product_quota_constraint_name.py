"""Fix tenant product quota check constraint name.

Revision ID: b1d8e6a4c902
Revises: a7c2d9e4f861
"""

from alembic import op
import sqlalchemy as sa


revision = "b1d8e6a4c902"
down_revision = "a7c2d9e4f861"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        sa.text(
            "ALTER TABLE tenants "
            "RENAME CONSTRAINT "
            "ck_tenants_ck_tenants_max_products_positive "
            "TO ck_tenants_max_products_positive"
        )
    )


def downgrade() -> None:
    op.execute(
        sa.text(
            "ALTER TABLE tenants "
            "RENAME CONSTRAINT "
            "ck_tenants_max_products_positive "
            "TO ck_tenants_ck_tenants_max_products_positive"
        )
    )
