
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
import logging
from threading import Event, Thread
from uuid import UUID, uuid4

from sqlalchemy import and_, func, or_, select, update
from sqlalchemy.orm import Session

from bamo.database.models.index_sync_job import IndexSyncJob
from bamo.database.models.product import Product
from bamo.ml.embeddings.service import EmbeddingService
from bamo.ml.feature_engineering.product_text import build_product_text
from bamo.ml.vector_store.index_manager import IndexManager
from bamo.ml.workers.safe_logging import log_safe_exception
from bamo.ml.workers.tenant_lock import (
    acquire_tenant_lock,
    tenant_lock_keys,
)


logger = logging.getLogger(__name__)

INDEX_SYNC_FAILURE_MESSAGE = "Index synchronization failed."


class LostJobClaim(Exception):
    """Raised when a worker no longer owns its synchronization job."""


class IndexSyncWorker:
    """Process product index synchronization jobs from the transactional outbox."""

    MAX_ATTEMPTS = 5
    LEASE_TIMEOUT = timedelta(minutes=5)
    LEASE_RENEWAL_INTERVAL_SECONDS = 60

    BASE_RETRY_DELAY = 30
    MAX_RETRY_DELAY = 3600

    def __init__(
        self,
        embedding_service: EmbeddingService,
        index_manager: IndexManager,
        embedding_batch_size: int = 1,
        session_factory: Callable[[], Session] | None = None,
    ) -> None:
        if embedding_batch_size <= 0:
            raise ValueError("Embedding batch size must be positive.")

        self.embedding_service = embedding_service
        self.index_manager = index_manager
        self.embedding_batch_size = embedding_batch_size
        self.session_factory = session_factory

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
        """Compatibility wrapper for the shared tenant-lock helper."""
        return tenant_lock_keys(tenant_id)

    def _acquire_tenant_lock(
        self,
        db: Session,
        tenant_id: UUID,
    ) -> None:
        """Compatibility wrapper for the shared tenant-lock helper."""
        acquire_tenant_lock(db, tenant_id)

    def _assert_claim_owned(self, lease_lost: Event) -> None:
        """Stop synchronization when the heartbeat detects lost ownership."""
        if lease_lost.is_set():
            raise LostJobClaim("Worker no longer owns this job.")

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

    def _claim_next_job(
        self,
        db: Session,
    ) -> tuple[UUID, UUID] | None:
        """
        Claim one available job and assign a unique ownership token.

        Expired jobs that have exhausted their retry attempts are
        permanently failed before another job is selected.
        """

        now = self._utc_now()
        expired_lease = now - self.LEASE_TIMEOUT

        exhausted_pending = and_(
            IndexSyncJob.status == "pending",
            IndexSyncJob.attempts >= self.MAX_ATTEMPTS,
        )

        exhausted_processing = and_(
            IndexSyncJob.status == "processing",
            IndexSyncJob.attempts >= self.MAX_ATTEMPTS,
            IndexSyncJob.locked_at.is_not(None),
            IndexSyncJob.locked_at <= expired_lease,
        )

        try:
            db.execute(
                update(IndexSyncJob)
                .where(
                    or_(
                        exhausted_pending,
                        exhausted_processing,
                    )
                )
                .values(
                    status="failed",
                    locked_at=None,
                    claim_token=None,
                    processed_at=now,
                    last_error=func.coalesce(
                        IndexSyncJob.last_error,
                        "Job lease expired after maximum attempts.",
                    ),
                )
            )

            available_job = and_(
                IndexSyncJob.status == "pending",
                IndexSyncJob.available_at <= now,
                IndexSyncJob.attempts < self.MAX_ATTEMPTS,
            )

            abandoned_job = and_(
                IndexSyncJob.status == "processing",
                IndexSyncJob.locked_at.is_not(None),
                IndexSyncJob.locked_at <= expired_lease,
                IndexSyncJob.attempts < self.MAX_ATTEMPTS,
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

            job = db.scalar(statement)

            if job is None:
                db.commit()
                return None

            claim_token = uuid4()

            job.status = "processing"
            job.attempts += 1
            job.locked_at = now
            job.claim_token = claim_token
            job.last_error = None
            job.processed_at = None

            job_id = job.id

            # Commit the claim before expensive ML work.
            db.commit()

            return job_id, claim_token

        except Exception:
            db.rollback()
            raise

    def _renew_lease(
        self,
        job_id: UUID,
        claim_token: UUID,
    ) -> bool:
        """
        Extend the lease only while this worker still owns the claim.

        A separate database session is used so the heartbeat never
        shares the processing session or its tenant advisory lock.
        """

        if self.session_factory is None:
            return False

        with self.session_factory() as heartbeat_db:
            try:
                result = heartbeat_db.execute(
                    update(IndexSyncJob)
                    .where(
                        IndexSyncJob.id == job_id,
                        IndexSyncJob.status == "processing",
                        IndexSyncJob.claim_token == claim_token,
                    )
                    .values(
                        locked_at=self._utc_now(),
                    )
                )

                if result.rowcount != 1:
                    heartbeat_db.rollback()
                    return False

                heartbeat_db.commit()
                return True

            except Exception:
                heartbeat_db.rollback()
                raise

    def _lease_heartbeat_loop(
        self,
        job_id: UUID,
        claim_token: UUID,
        stop_event: Event,
        lease_lost: Event,
    ) -> None:
        """
        Periodically renew the job lease using independent DB sessions.

        Transient database errors are logged and retried at the next
        interval. A confirmed ownership mismatch stops the heartbeat.
        """

        while not stop_event.wait(
            self.LEASE_RENEWAL_INTERVAL_SECONDS
        ):
            try:
                renewed = self._renew_lease(
                    job_id,
                    claim_token,
                )

                if not renewed:
                    lease_lost.set()

                    logger.warning(
                        "Worker lost ownership of index sync job %s. "
                        "Lease renewal was rejected.",
                        job_id,
                    )
                    return

                logger.debug(
                    "Renewed lease for index sync job %s.",
                    job_id,
                )

            except Exception as error:
                log_safe_exception(
                    logger,
                    logging.WARNING,
                    "Could not renew lease for index sync job %s. "
                    "The heartbeat will retry.",
                    job_id,
                    error=error,
                )

    def _synchronize_job(
        self,
        db: Session,
        job: IndexSyncJob,
        lease_lost: Event | None = None,
    ) -> None:
        """
        Synchronize the latest product state under a tenant-level lock.

        The index is reloaded after acquiring the lock to prevent
        separate worker processes from overwriting newer snapshots.
        """

        if lease_lost is None:
            lease_lost = Event()

        self._acquire_tenant_lock(db, job.tenant_id)

        self._assert_claim_owned(lease_lost)

        # Always reload after acquiring the lock.
        index_exists = self._reload_tenant_index(job.tenant_id)

        # Read the latest product state after acquiring the lock.
        product = db.scalar(
            select(Product).where(
                Product.id == job.product_id,
                Product.tenant_id == job.tenant_id,
            )
        )

        self._assert_claim_owned(lease_lost)

        if product is not None and product.is_active:
            product_text = build_product_text(product)

            embeddings = self.embedding_service.encode(
                [product_text],
                batch_size=self.embedding_batch_size,
            )

            # Do not publish a result if ownership was lost during
            # the potentially expensive embedding operation.
            self._assert_claim_owned(lease_lost)

            self.index_manager.upsert_products(
                job.tenant_id,
                [job.product_id],
                embeddings,
            )

            self._assert_claim_owned(lease_lost)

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

        self._assert_claim_owned(lease_lost)

        self.index_manager.remove_products(
            job.tenant_id,
            [job.product_id],
        )

        self._assert_claim_owned(lease_lost)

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
        claim_token: UUID,
    ) -> bool:
        """
        Complete a job only if this worker still owns its claim.

        Returns False if another worker has reclaimed the job.
        """

        result = db.execute(
            update(IndexSyncJob)
            .where(
                IndexSyncJob.id == job_id,
                IndexSyncJob.status == "processing",
                IndexSyncJob.claim_token == claim_token,
            )
            .values(
                status="completed",
                locked_at=None,
                claim_token=None,
                last_error=None,
                processed_at=self._utc_now(),
            )
        )

        if result.rowcount != 1:
            db.rollback()

            logger.warning(
                "Worker lost ownership of index sync job %s; "
                "completion was rejected.",
                job_id,
            )
            return False

        # This commit also releases the transaction-scoped tenant lock.
        db.commit()
        return True

    def _retry_delay(self, attempts: int) -> int:
        delay = self.BASE_RETRY_DELAY * (2 ** max(attempts - 1, 0))
        return min(delay, self.MAX_RETRY_DELAY)

    def _record_failure(
        self,
        db: Session,
        job_id: UUID,
        claim_token: UUID,
        error: Exception,
    ) -> bool:
        """
        Schedule a retry or permanently fail a job.

        Only the worker holding the current claim token may change
        the job's failure state.
        """

        # Release any transaction-scoped tenant advisory lock.
        db.rollback()

        attempts = db.scalar(
            select(IndexSyncJob.attempts).where(
                IndexSyncJob.id == job_id,
                IndexSyncJob.status == "processing",
                IndexSyncJob.claim_token == claim_token,
            )
        )

        if attempts is None:
            logger.warning(
                "Worker lost ownership of index sync job %s; "
                "failure update was rejected.",
                job_id,
            )
            return False

        error_message = INDEX_SYNC_FAILURE_MESSAGE
        now = self._utc_now()

        if attempts >= self.MAX_ATTEMPTS:
            values = {
                "status": "failed",
                "locked_at": None,
                "claim_token": None,
                "last_error": error_message,
                "processed_at": now,
            }

        else:
            delay = self._retry_delay(attempts)

            values = {
                "status": "pending",
                "locked_at": None,
                "claim_token": None,
                "last_error": error_message,
                "available_at": now + timedelta(seconds=delay),
                "processed_at": None,
            }

        result = db.execute(
            update(IndexSyncJob)
            .where(
                IndexSyncJob.id == job_id,
                IndexSyncJob.status == "processing",
                IndexSyncJob.claim_token == claim_token,
            )
            .values(**values)
        )

        if result.rowcount != 1:
            db.rollback()

            logger.warning(
                "Worker lost ownership of index sync job %s "
                "while recording failure.",
                job_id,
            )
            return False

        db.commit()

        if attempts >= self.MAX_ATTEMPTS:
            log_safe_exception(
                logger,
                logging.ERROR,
                "Index sync job %s permanently failed after %s attempts.",
                job_id,
                attempts,
                error=error,
            )

        else:
            log_safe_exception(
                logger,
                logging.WARNING,
                "Index sync job %s failed. Retry scheduled in %s seconds.",
                job_id,
                delay,
                error=error,
            )

        return True

    def process_next_job(self, db: Session) -> bool:
        """
        Process one available job.

        Returns True if a job was claimed; otherwise False.
        """

        claim = self._claim_next_job(db)

        if claim is None:
            return False

        job_id, claim_token = claim

        stop_event = Event()
        lease_lost = Event()
        heartbeat_thread = None

        if self.session_factory is not None:
            heartbeat_thread = Thread(
                target=self._lease_heartbeat_loop,
                args=(
                    job_id,
                    claim_token,
                    stop_event,
                    lease_lost,
                ),
                name=f"index-sync-heartbeat-{job_id}",
                daemon=True,
            )
            heartbeat_thread.start()

        try:
            job = db.get(IndexSyncJob, job_id)

            if job is None:
                return True

            self._synchronize_job(
                db,
                job,
                lease_lost,
            )

            self._assert_claim_owned(lease_lost)

            self._mark_completed(
                db,
                job_id,
                claim_token,
            )

        except LostJobClaim:
            db.rollback()

            logger.warning(
                "Stopped processing index sync job %s because "
                "the worker no longer owns its claim.",
                job_id,
            )

        except Exception as error:
            # Stop the heartbeat before changing the job's state.
            stop_event.set()

            if heartbeat_thread is not None:
                heartbeat_thread.join()

            if lease_lost.is_set():
                db.rollback()

                logger.warning(
                    "Skipping failure update for index sync job %s "
                    "because ownership was lost.",
                    job_id,
                )
            else:
                self._record_failure(
                    db,
                    job_id,
                    claim_token,
                    error,
                )

        finally:
            stop_event.set()

            if heartbeat_thread is not None:
                heartbeat_thread.join()

        return True
