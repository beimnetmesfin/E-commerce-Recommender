
from datetime import datetime, timedelta, timezone
import hashlib
import logging
import struct
from uuid import UUID

from sqlalchemy import and_, func, or_, select
from sqlalchemy.orm import Session

from bamo.database.models.index_sync_job import IndexSyncJob
from bamo.database.models.product import Product
from bamo.ml.embeddings.service import EmbeddingService
from bamo.ml.feature_engineering.product_text import build_product_text
from bamo.ml.vector_store.index_manager import IndexManager


logger = logging.getLogger(__name__)


class IndexSyncWorker:
    """Process product index synchronization jobs from the transactional outbox."""

    MAX_ATTEMPTS = 5
    LEASE_TIMEOUT = timedelta(minutes=5)

    BASE_RETRY_DELAY = 30
    MAX_RETRY_DELAY = 3600

    def __init__(
        self,
        embedding_service: EmbeddingService,
        index_manager: IndexManager,
        embedding_batch_size: int = 1,
    ) -> None:
        if embedding_batch_size <= 0:
            raise ValueError("Embedding batch size must be positive.")

        self.embedding_service = embedding_service
        self.index_manager = index_manager
        self.embedding_batch_size = embedding_batch_size

        if self.embedding_service.dimension != self.index_manager.dimension:
            raise ValueError(
                "Embedding service dimension does not match "
                "the index manager dimension."
            )

    @staticmethod
    def _utc_now() -> datetime:
        return datetime.now(timezone.utc)

    @staticmethod
    def _tenant_lock_keys(tenant_id: UUID) -> tuple[int, int]:
        """
        Generate deterministic PostgreSQL advisory-lock keys.

        A 64-bit BLAKE2 digest is split into two signed 32-bit integers.
        """

        digest = hashlib.blake2b(
            tenant_id.bytes,
            digest_size=8,
        ).digest()

        return struct.unpack("!ii", digest)

    def _acquire_tenant_lock(
        self,
        db: Session,
        tenant_id: UUID,
    ) -> None:
        """
        Acquire a transaction-scoped PostgreSQL lock for one tenant.

        The lock remains held until the SQLAlchemy transaction commits
        or rolls back.
        """

        if db.get_bind().dialect.name != "postgresql":
            logger.debug(
                "PostgreSQL advisory locks are unavailable for this "
                "database dialect. Assuming single-worker test execution."
            )
            return

        key1, key2 = self._tenant_lock_keys(tenant_id)

        db.execute(
            select(
                func.pg_advisory_xact_lock(key1, key2)
            )
        )

    def _reload_tenant_index(self, tenant_id: UUID) -> bool:
        """
        Discard this process's potentially stale index and load
        the latest persisted tenant snapshot.

        Must be called after acquiring the tenant advisory lock.

        Returns False if the tenant has no saved index yet.
        """

        if self.index_manager.is_tenant_loaded(tenant_id):
            self.index_manager.unload_tenant(tenant_id)

        try:
            self.index_manager.load_tenant(tenant_id)
            return True

        except FileNotFoundError:
            return False

    def _claim_next_job(self, db: Session) -> UUID | None:
        """Claim one available job without blocking other workers."""

        now = self._utc_now()
        expired_lease = now - self.LEASE_TIMEOUT

        available_job = and_(
            IndexSyncJob.status == "pending",
            IndexSyncJob.available_at <= now,
        )

        abandoned_job = and_(
            IndexSyncJob.status == "processing",
            IndexSyncJob.locked_at.is_not(None),
            IndexSyncJob.locked_at <= expired_lease,
        )

        statement = (
            select(IndexSyncJob)
            .where(or_(available_job, abandoned_job))
            .order_by(
                IndexSyncJob.created_at.asc(),
                IndexSyncJob.id.asc(),
            )
            .limit(1)
            .with_for_update(skip_locked=True)
        )

        try:
            job = db.scalar(statement)

            if job is None:
                db.rollback()
                return None

            job.status = "processing"
            job.attempts += 1
            job.locked_at = now
            job.last_error = None
            job.processed_at = None

            job_id = job.id

            # Release the job-row lock before expensive ML work.
            db.commit()

            return job_id

        except Exception:
            db.rollback()
            raise

    def _synchronize_job(
        self,
        db: Session,
        job: IndexSyncJob,
    ) -> None:
        """
        Synchronize the latest product state under a tenant-level lock.

        The index is reloaded after acquiring the lock to prevent
        separate worker processes from overwriting newer snapshots.
        """

        self._acquire_tenant_lock(db, job.tenant_id)

        # Always reload after acquiring the lock.
        index_exists = self._reload_tenant_index(job.tenant_id)

        # Read the latest product state after acquiring the lock.
        product = db.scalar(
            select(Product).where(
                Product.id == job.product_id,
                Product.tenant_id == job.tenant_id,
            )
        )

        if product is not None and product.is_active:
            product_text = build_product_text(product)

            embeddings = self.embedding_service.encode(
                [product_text],
                batch_size=self.embedding_batch_size,
            )

            # Create or update the tenant index.
            self.index_manager.upsert_products(
                job.tenant_id,
                [job.product_id],
                embeddings,
            )

            self.index_manager.save_tenant(job.tenant_id)

            logger.info(
                "Indexed product %s for tenant %s.",
                job.product_id,
                job.tenant_id,
            )
            return

        # Deleted or inactive product.
        if not index_exists:
            logger.info(
                "No existing index for tenant %s; nothing to remove.",
                job.tenant_id,
            )
            return

        self.index_manager.remove_products(
            job.tenant_id,
            [job.product_id],
        )

        self.index_manager.save_tenant(job.tenant_id)

        logger.info(
            "Removed product %s from tenant %s index.",
            job.product_id,
            job.tenant_id,
        )

    def _mark_completed(
        self,
        db: Session,
        job_id: UUID,
    ) -> None:
        job = db.get(IndexSyncJob, job_id)

        if job is None:
            return

        job.status = "completed"
        job.locked_at = None
        job.last_error = None
        job.processed_at = self._utc_now()

        # This commit also releases the transaction-scoped tenant lock.
        db.commit()

    def _retry_delay(self, attempts: int) -> int:
        delay = self.BASE_RETRY_DELAY * (2 ** max(attempts - 1, 0))
        return min(delay, self.MAX_RETRY_DELAY)

    def _record_failure(
        self,
        db: Session,
        job_id: UUID,
        error: Exception,
    ) -> None:
        """Schedule a retry or mark a job as permanently failed."""

        # Rollback releases any transaction-scoped advisory lock.
        db.rollback()

        job = db.get(IndexSyncJob, job_id)

        if job is None:
            return

        job.last_error = str(error)[:4000]
        job.locked_at = None

        if job.attempts >= self.MAX_ATTEMPTS:
            job.status = "failed"
            job.processed_at = self._utc_now()

            logger.error(
                "Index sync job %s permanently failed after %s attempts.",
                job.id,
                job.attempts,
                exc_info=(
                    type(error),
                    error,
                    error.__traceback__,
                ),
            )

        else:
            delay = self._retry_delay(job.attempts)

            job.status = "pending"
            job.available_at = (
                self._utc_now() + timedelta(seconds=delay)
            )
            job.processed_at = None

            logger.warning(
                "Index sync job %s failed. Retry scheduled in %s seconds.",
                job.id,
                delay,
                exc_info=(
                    type(error),
                    error,
                    error.__traceback__,
                ),
            )

        db.commit()

    def process_next_job(self, db: Session) -> bool:
        """
        Process one available job.

        Returns True if a job was claimed; otherwise False.
        """

        job_id = self._claim_next_job(db)

        if job_id is None:
            return False

        try:
            job = db.get(IndexSyncJob, job_id)

            if job is None:
                return True

            self._synchronize_job(db, job)

            # Commit the completed job and release the tenant lock.
            self._mark_completed(db, job_id)

        except Exception as error:
            self._record_failure(db, job_id, error)

        return True
