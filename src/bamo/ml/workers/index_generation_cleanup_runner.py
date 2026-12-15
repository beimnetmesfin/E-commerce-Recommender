import logging
from collections.abc import Callable

from sqlalchemy import select
from sqlalchemy.orm import Session

from bamo.database.models.tenant import Tenant
from bamo.ml.vector_store.index_manager import IndexManager
from bamo.ml.workers.index_generation_cleanup import (
    cleanup_tenant_generations,
)
from bamo.ml.workers.safe_logging import log_safe_exception


logger = logging.getLogger(__name__)


def cleanup_all_tenant_generations(
    session_factory: Callable[[], Session],
    index_manager: IndexManager,
) -> bool:
    """
    Run one generation-cleanup cycle across all database tenants.

    Each tenant is processed in its own database session and
    transaction. A failure for one tenant does not prevent processing
    the remaining tenants.

    Returns:
        True if tenant discovery and all tenant cleanups succeeded.
        False if discovery or at least one tenant cleanup failed.
    """

    # Discover tenant IDs separately so the discovery transaction
    # does not remain open while cleanup processes individual tenants.
    try:
        with session_factory() as discovery_db:
            tenant_ids = discovery_db.scalars(
                select(Tenant.id).order_by(Tenant.id)
            ).all()

    except Exception as exc:
        log_safe_exception(
            logger,
            logging.ERROR,
            "Unable to discover tenants for index generation cleanup.",
            error=exc,
        )
        return False

    logger.info(
        "Starting index generation cleanup for %s tenants.",
        len(tenant_ids),
    )

    all_succeeded = True
    processed_tenants = 0
    deleted_generations = 0

    for tenant_id in tenant_ids:
        db = session_factory()

        try:
            deleted = cleanup_tenant_generations(
                db=db,
                index_manager=index_manager,
                tenant_id=tenant_id,
            )

            # Commit releases the transaction-scoped tenant advisory lock.
            db.commit()

            processed_tenants += 1
            deleted_generations += len(deleted)

            logger.info(
                "Generation cleanup completed for tenant %s: "
                "%s obsolete generations deleted.",
                tenant_id,
                len(deleted),
            )

        except Exception as exc:
            all_succeeded = False

            try:
                db.rollback()
            except Exception as rollback_error:
                log_safe_exception(
                    logger,
                    logging.ERROR,
                    "Rollback failed after generation cleanup error "
                    "for tenant %s.",
                    tenant_id,
                    error=rollback_error,
                )

            log_safe_exception(
                logger,
                logging.ERROR,
                "Generation cleanup failed for tenant %s. "
                "Continuing with the next tenant.",
                tenant_id,
                error=exc,
            )

        finally:
            db.close()

    logger.info(
        "Index generation cleanup cycle finished. "
        "Tenants processed: %s/%s. "
        "Generations deleted: %s. Success: %s.",
        processed_tenants,
        len(tenant_ids),
        deleted_generations,
        all_succeeded,
    )

    return all_succeeded
