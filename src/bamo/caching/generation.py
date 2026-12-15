from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from bamo.database.models.tenant import Tenant


class TenantCacheGenerationError(RuntimeError):
    """Raised when a tenant cache generation cannot be accessed."""


def bump_recommendation_cache_generation(
    db: Session,
    tenant_id: UUID,
) -> int:
    """
    Atomically increment a tenant's recommendation cache generation.

    This function deliberately does not commit. The caller must commit
    the increment together with the data mutation that requires it.

    If the caller rolls back, the generation increment is rolled back too.
    """

    statement = (
        update(Tenant)
        .where(Tenant.id == tenant_id)
        .values(
            recommendation_cache_generation=(
                Tenant.recommendation_cache_generation + 1
            )
        )
        .execution_options(synchronize_session=False)
    )

    result = db.execute(statement)

    if result.rowcount != 1:
        raise TenantCacheGenerationError(
            f"Tenant '{tenant_id}' was not found while updating "
            "recommendation cache generation."
        )

    generation = db.scalar(
        select(Tenant.recommendation_cache_generation).where(
            Tenant.id == tenant_id
        )
    )

    if generation is None:
        raise TenantCacheGenerationError(
            f"Could not read recommendation cache generation "
            f"for tenant '{tenant_id}'."
        )

    return generation


def get_recommendation_cache_generation(
    db: Session,
    tenant_id: UUID,
) -> int:
    """
    Read the current generation directly from the database.

    Selecting the scalar column avoids relying on a potentially stale
    Tenant ORM object already present in the SQLAlchemy identity map.
    """

    generation = db.scalar(
        select(Tenant.recommendation_cache_generation).where(
            Tenant.id == tenant_id
        )
    )

    if generation is None:
        raise TenantCacheGenerationError(
            f"Tenant '{tenant_id}' was not found while reading "
            "recommendation cache generation."
        )

    return generation