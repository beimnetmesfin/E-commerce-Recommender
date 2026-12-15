
"""Add claim ownership token to index synchronization jobs.

Revision ID: b61e7f9a2c40
Revises: c4a8f2d19e63
"""

from alembic import op
import sqlalchemy as sa


revision = "b61e7f9a2c40"
down_revision = "c4a8f2d19e63"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "index_sync_jobs",
        sa.Column(
            "claim_token",
            sa.Uuid(),
            nullable=True,
        ),
    )


def downgrade() -> None:
    op.drop_column(
        "index_sync_jobs",
        "claim_token",
    )
