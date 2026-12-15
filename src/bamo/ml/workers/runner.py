
import logging
import os
import signal
import time
from collections.abc import Callable
from threading import Event
from types import FrameType

from sqlalchemy.orm import Session

from bamo.config import get_settings
from bamo.database.session import (
    dispose_database_engine,
    get_session_factory,
)
from bamo.ml.embeddings.service import EmbeddingService
from bamo.ml.vector_store.index_manager import IndexManager
from bamo.ml.workers.index_generation_cleanup_runner import (
    cleanup_all_tenant_generations,
)
from bamo.ml.workers.index_sync_worker import IndexSyncWorker
from bamo.ml.workers.safe_logging import log_safe_exception


logger = logging.getLogger(__name__)

POLL_INTERVAL_SECONDS = 2
CLEANUP_RETRY_INTERVAL_SECONDS = 300


def run_cleanup_cycle(
    session_factory: Callable[[], Session],
    index_manager: IndexManager,
    cleanup_interval_seconds: int,
) -> int:
    """
    Execute one cleanup cycle and return the delay before the next one.

    Successful cycles use the configured cleanup interval.
    Failed cycles retry after five minutes.
    """

    try:
        succeeded = cleanup_all_tenant_generations(
            session_factory=session_factory,
            index_manager=index_manager,
        )

    except Exception as exc:
        log_safe_exception(
            logger,
            logging.ERROR,
            "Unexpected index generation cleanup error.",
            error=exc,
        )
        succeeded = False

    if succeeded:
        logger.info(
            "Next index generation cleanup scheduled in %s seconds.",
            cleanup_interval_seconds,
        )
        return cleanup_interval_seconds

    logger.warning(
        "Index generation cleanup was unsuccessful. "
        "Retrying in %s seconds.",
        CLEANUP_RETRY_INTERVAL_SECONDS,
    )

    return CLEANUP_RETRY_INTERVAL_SECONDS


def run_worker(shutdown_event: Event | None = None) -> None:
    """
    Process index synchronization jobs and periodically clean obsolete
    tenant generations.

    When shutdown is requested, no new jobs are claimed. An active job
    is allowed to finish before this function returns.
    """

    if shutdown_event is None:
        shutdown_event = Event()

    logger.info("Starting BAMO index synchronization worker.")

    try:
        settings = get_settings()
        cleanup_interval_seconds = (
            settings.index_generation_cleanup_interval_seconds
        )

        session_factory = get_session_factory()

        # Initialize shared ML dependencies once.
        embedding_service = EmbeddingService()

        index_manager = IndexManager(
            dimension=embedding_service.dimension,
            storage_dir=os.getenv(
                "BAMO_INDEX_STORAGE_DIR",
                "models/tenant_indexes",
            ),
        )

        worker = IndexSyncWorker(
            embedding_service=embedding_service,
            index_manager=index_manager,
            session_factory=session_factory,
        )

        logger.info("BAMO index synchronization worker is ready.")
        logger.info(
            "Index generation cleanup interval: %s seconds.",
            cleanup_interval_seconds,
        )

        # The first cleanup cycle runs immediately after startup.
        next_cleanup_at = time.monotonic()

        while not shutdown_event.is_set():
            try:
                if time.monotonic() >= next_cleanup_at:
                    next_delay = run_cleanup_cycle(
                        session_factory=session_factory,
                        index_manager=index_manager,
                        cleanup_interval_seconds=cleanup_interval_seconds,
                    )

                    # Schedule from completion time, not cycle start time.
                    next_cleanup_at = time.monotonic() + next_delay

                # A shutdown request during cleanup must prevent another
                # job from being claimed.
                if shutdown_event.is_set():
                    break

                # Each job receives a fresh database session.
                # process_next_job finishes its current job and heartbeat
                # before returning.
                with session_factory() as db:
                    processed = worker.process_next_job(db)

                if not processed:
                    shutdown_event.wait(POLL_INTERVAL_SECONDS)

            except Exception as exc:
                log_safe_exception(
                    logger,
                    logging.ERROR,
                    "Unexpected worker error. Retrying after %s seconds.",
                    POLL_INTERVAL_SECONDS,
                    error=exc,
                )

                shutdown_event.wait(POLL_INTERVAL_SECONDS)

    finally:
        try:
            dispose_database_engine()
        finally:
            logger.info(
                "BAMO index synchronization worker stopped gracefully."
            )


def _handle_shutdown_signal(
    signum: int,
    frame: FrameType | None,
    shutdown_event: Event,
) -> None:
    """Request graceful worker shutdown without interrupting active work."""

    try:
        signal_name = signal.Signals(signum).name
    except ValueError:
        signal_name = str(signum)

    logger.info(
        "Received %s. Graceful worker shutdown requested.",
        signal_name,
    )

    shutdown_event.set()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
    )

    shutdown_event = Event()

    previous_sigint = signal.getsignal(signal.SIGINT)
    previous_sigterm = signal.getsignal(signal.SIGTERM)

    try:
        signal.signal(
            signal.SIGINT,
            lambda signum, frame: _handle_shutdown_signal(
                signum, frame, shutdown_event
            ),
        )

        signal.signal(
            signal.SIGTERM,
            lambda signum, frame: _handle_shutdown_signal(
                signum, frame, shutdown_event
            ),
        )

        run_worker(shutdown_event)

    finally:
        signal.signal(signal.SIGINT, previous_sigint)
        signal.signal(signal.SIGTERM, previous_sigterm)


if __name__ == "__main__":
    main()
