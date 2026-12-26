
import hashlib
import logging
import struct
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from bamo.config import get_settings


logger = logging.getLogger(__name__)


def tenant_lock_keys(tenant_id: UUID) -> tuple[int, int]:
    """
    Generate deterministic PostgreSQL advisory-lock keys.

    A 64-bit BLAKE2 digest is split into two signed 32-bit integers.
    """

    digest = hashlib.blake2b(
        tenant_id.bytes,
        digest_size=8,
    ).digest()

    return struct.unpack("!ii", digest)


def acquire_tenant_lock(
    db: Session,
    tenant_id: UUID,
) -> None:
    """
    Acquire a transaction-scoped PostgreSQL advisory lock.

    The lock remains held until the current database transaction
    commits or rolls back.

    PostgreSQL lock acquisition is limited by the configured timeout.
    A timeout raises a database exception, allowing the worker's
    existing retry and failure-handling logic to process it.

    For non-PostgreSQL databases, locking is skipped. This supports
    single-worker SQLite unit tests.
    """

    if db.get_bind().dialect.name != "postgresql":
        logger.debug(
            "PostgreSQL advisory locks are unavailable for this "
            "database dialect. Assuming single-worker test execution."
        )
        return

    key1, key2 = tenant_lock_keys(tenant_id)

    timeout_seconds = (
        get_settings().index_tenant_lock_timeout_seconds
    )

    db.execute(
        select(
            func.set_config(
                "lock_timeout",
                f"{timeout_seconds}s",
                True,
            )
        )
    )

    db.execute(
        select(
            func.pg_advisory_xact_lock(key1, key2)
        )
    )
