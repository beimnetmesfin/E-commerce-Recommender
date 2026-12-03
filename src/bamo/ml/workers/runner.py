
import logging
import os
import time

from bamo.database.session import get_session_factory
from bamo.ml.embeddings.service import EmbeddingService
from bamo.ml.vector_store.index_manager import IndexManager
from bamo.ml.workers.index_sync_worker import IndexSyncWorker


logger = logging.getLogger(__name__)

POLL_INTERVAL_SECONDS = 2


def run_worker() -> None:
    """
    Continuously process product index synchronization jobs.

    The embedding model and IndexManager are initialized once
    and reused throughout the worker's lifetime.
    """

    logger.info("Starting BAMO index synchronization worker.")

    # Initialize shared dependencies once.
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
    )

    session_factory = get_session_factory()

    logger.info("BAMO index synchronization worker is ready.")

    while True:
        try:
            # Use a fresh database session for every job.
            with session_factory() as db:
                processed = worker.process_next_job(db)

            if not processed:
                time.sleep(POLL_INTERVAL_SECONDS)

        except KeyboardInterrupt:
            logger.info("Worker shutdown requested.")
            break

        except Exception:
            logger.exception(
                "Unexpected worker error. Retrying after %s seconds.",
                POLL_INTERVAL_SECONDS,
            )

            time.sleep(POLL_INTERVAL_SECONDS)

    logger.info("BAMO index synchronization worker stopped.")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
    )

    try:
        run_worker()
    except KeyboardInterrupt:
        logger.info("Worker interrupted during startup or shutdown.")


if __name__ == "__main__":
    main()
