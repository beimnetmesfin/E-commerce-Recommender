
"""enforce tenant-aware event foreign keys

Revision ID: d702a440c72e
Revises: 86d3e156a8a3
Create Date: 2026-12-01 23:18:36.716229

"""

from typing import Sequence, Union

from alembic import op


# revision identifiers, used by Alembic.
revision: str = "d702a440c72e"
down_revision: Union[str, Sequence[str], None] = "86d3e156a8a3"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""

    # 1. Create the referenced composite unique constraints first.
    op.create_unique_constraint(
        "uq_customers_tenant_id_id",
        "customers",
        ["tenant_id", "id"],
    )

    op.create_unique_constraint(
        "uq_products_tenant_id_id",
        "products",
        ["tenant_id", "id"],
    )

    # 2. Remove the old product-only foreign key.
    op.drop_constraint(
        op.f("fk_events_product_id_products"),
        "events",
        type_="foreignkey",
    )

    # 3. Ensure an event's product belongs to the same tenant.
    op.create_foreign_key(
        "fk_events_tenant_product",
        "events",
        "products",
        ["tenant_id", "product_id"],
        ["tenant_id", "id"],
        ondelete="RESTRICT",
    )

    # 4. Ensure an event's customer belongs to the same tenant.
    op.create_foreign_key(
        "fk_events_tenant_customer",
        "events",
        "customers",
        ["tenant_id", "customer_id"],
        ["tenant_id", "id"],
    )


def downgrade() -> None:
    """Restore the previous schema."""

    # 1. Remove tenant-aware composite foreign keys.
    op.drop_constraint(
        "fk_events_tenant_customer",
        "events",
        type_="foreignkey",
    )

    op.drop_constraint(
        "fk_events_tenant_product",
        "events",
        type_="foreignkey",
    )

    # 2. Restore the original product foreign key.
    op.create_foreign_key(
        op.f("fk_events_product_id_products"),
        "events",
        "products",
        ["product_id"],
        ["id"],
    )

    # 3. Remove the additional composite unique constraints.
    op.drop_constraint(
        "uq_products_tenant_id_id",
        "products",
        type_="unique",
    )

    op.drop_constraint(
        "uq_customers_tenant_id_id",
        "customers",
        type_="unique",
    )
