"""Tighten default sequence privileges for the runtime role.

Revision ID: f3a91c7d2e84
Revises: c8f4a2d91e73
"""

from alembic import op


revision = "f3a91c7d2e84"
down_revision = "c8f4a2d91e73"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Remove unnecessary UPDATE access to future sequences."""
    op.execute(
        """
        ALTER DEFAULT PRIVILEGES
        FOR ROLE bamo_migrator
        IN SCHEMA public
        REVOKE UPDATE ON SEQUENCES FROM bamo_app
        """
    )


def downgrade() -> None:
    """Restore the original default sequence UPDATE privilege."""
    op.execute(
        """
        ALTER DEFAULT PRIVILEGES
        FOR ROLE bamo_migrator
        IN SCHEMA public
        GRANT UPDATE ON SEQUENCES TO bamo_app
        """
    )
