"""Add tenant recommendation cache generation.

Revision ID: c4a8f2d19e63
Revises: 1e4ae45c05bd
Create Date: 2026-12-09
"""

from alembic import op
import sqlalchemy as sa


revision = "c4a8f2d19e63"
down_revision = "1e4ae45c05bd"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "tenants",
        sa.Column(
            "recommendation_cache_generation",
            sa.BigInteger(),
            server_default="0",
            nullable=False,
        ),
    )


def downgrade() -> None:
    op.drop_column(
        "tenants",
        "recommendation_cache_generation",
    )