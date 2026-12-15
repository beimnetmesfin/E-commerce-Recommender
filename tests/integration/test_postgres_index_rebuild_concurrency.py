from decimal import Decimal
from threading import Event, Thread
from uuid import uuid4

import numpy as np
import pytest

from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import sessionmaker

from bamo.database.models import Product, Tenant
from bamo.database.models.index_sync_job import IndexSyncJob
from bamo.ml.vector_store.index_manager import IndexManager
from bamo.ml.workers.index_sync_worker import IndexSyncWorker
from bamo.ml.workers.tenant_index_builder import TenantIndexBuilder


class FakeEmbeddingService:
    """Generate predictable embeddings for concurrency tests."""

    dimension = 4

    def encode(self, texts, batch_size=32):
        embeddings = []

        for product_text in texts:
            if "Existing Rebuild Product" in product_text:
                embeddings.append([1.0, 0.0, 0.0, 0.0])

            elif "New Concurrent Product" in product_text:
                embeddings.append([0.0, 1.0, 0.0, 0.0])

            else:
                raise ValueError(
                    f"Unexpected product text: {product_text}"
                )

        return np.asarray(embeddings, dtype=np.float32)


class BlockingIndexManager(IndexManager):
    """
    Pause snapshot publication after the builder has read and
    embedded its products, while it still holds the tenant lock.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.replace_started = Event()
        self.release_replace = Event()

    def replace_tenant_index(self, *args, **kwargs):
        self.replace_started.set()

        if not self.release_replace.wait(timeout=15):
            raise TimeoutError(
                "Timed out waiting to publish rebuilt tenant index."
            )

        return super().replace_tenant_index(*args, **kwargs)


class TrackingIndexSyncWorker(IndexSyncWorker):
    """Expose when the worker is about to acquire the tenant lock."""

    def __init__(self, *args, lock_attempted, **kwargs):
        super().__init__(*args, **kwargs)
        self.lock_attempted = lock_attempted

    def _acquire_tenant_lock(self, db, tenant_id):
        self.lock_attempted.set()
        return super()._acquire_tenant_lock(db, tenant_id)


@pytest.fixture
def postgres_sessions():
    """
    Use the dedicated PostgreSQL integration-test database.

    Never run this test against the normal development database.
    """

    import os

    database_url = os.getenv("BAMO_TEST_DATABASE_URL")

    if not database_url:
        pytest.skip("BAMO_TEST_DATABASE_URL is not configured.")

    engine = create_engine(
        database_url,
        pool_size=4,
        max_overflow=2,
        pool_pre_ping=True,
    )

    try:
        # Verify the identity of the actual PostgreSQL database.
        with engine.connect() as connection:
            database_name = connection.execute(
                text("SELECT current_database()")
            ).scalar_one()

        # A wrong database is a safety failure, not a skipped test.
        if database_name != "bamo_test":
            pytest.fail(
                "Safety check failed: concurrency tests "
                "must run against bamo_test."
            )

        TestingSession = sessionmaker(
            bind=engine,
            autoflush=False,
            expire_on_commit=False,
        )

        yield TestingSession

    finally:
        # Dispose even if connection validation or the test fails.
        engine.dispose()


def create_product(db, tenant_id, external_id, title):
    product = Product(
        tenant_id=tenant_id,
        external_id=external_id,
        title=title,
        description=f"{title} description",
        category="Electronics",
        subcategory="Accessories",
        price=Decimal("100.00"),
        currency="ETB",
        stock=10,
        is_active=True,
    )

    db.add(product)
    db.commit()
    db.refresh(product)

    return product


def test_full_rebuild_and_incremental_worker_serialize_same_tenant(
    postgres_sessions,
    tmp_path,
):
    storage_dir = tmp_path / "tenant_indexes"

    builder_manager = BlockingIndexManager(
        dimension=4,
        storage_dir=storage_dir,
    )

    worker_manager = IndexManager(
        dimension=4,
        storage_dir=storage_dir,
    )

    embedding_service = FakeEmbeddingService()

    builder = TenantIndexBuilder(
        embedding_service=embedding_service,
        index_manager=builder_manager,
        product_batch_size=100,
        embedding_batch_size=32,
    )

    builder_started = Event()
    worker_lock_attempted = Event()
    worker_finished = Event()

    builder_errors = []
    worker_errors = []
    worker_results = []

    with postgres_sessions() as db:
        tenant = Tenant(
            name="Rebuild Concurrency Test",
            slug=f"rebuild-concurrency-{uuid4().hex}",
        )

        db.add(tenant)
        db.commit()
        db.refresh(tenant)

        tenant_id = tenant.id

    existing_product_id = None
    new_product_id = None

    builder_thread = None
    worker_thread = None

    try:
        # Create the product that the full rebuild should index.
        with postgres_sessions() as db:
            existing_product = create_product(
                db,
                tenant_id,
                "REBUILD-001",
                "Existing Rebuild Product",
            )

            existing_product_id = existing_product.id

        # Run the full rebuild in its own database session.
        def run_rebuild():
            try:
                with postgres_sessions() as db:
                    builder.build_tenant_index(db, tenant_id)

                    # Commit releases the transaction-scoped
                    # PostgreSQL advisory lock.
                    db.commit()

            except Exception as error:
                builder_errors.append(error)

            finally:
                builder_started.set()

        builder_thread = Thread(
            target=run_rebuild,
            daemon=True,
        )

        builder_thread.start()

        # The builder has finished reading and embedding its products.
        # It is paused immediately before snapshot publication.
        assert builder_manager.replace_started.wait(timeout=10), (
            "The rebuild did not reach snapshot publication."
        )

        # Insert a new product and its outbox job while the rebuild
        # still holds the tenant advisory lock.
        with postgres_sessions() as db:
            new_product = create_product(
                db,
                tenant_id,
                "CONCURRENT-001",
                "New Concurrent Product",
            )

            new_product_id = new_product.id

            job = IndexSyncJob(
                tenant_id=tenant_id,
                product_id=new_product_id,
            )

            db.add(job)
            db.commit()

        # Start a separate worker process simulation.
        worker = TrackingIndexSyncWorker(
            embedding_service=FakeEmbeddingService(),
            index_manager=worker_manager,
            lock_attempted=worker_lock_attempted,
        )

        def run_worker():
            try:
                with postgres_sessions() as db:
                    result = worker.process_next_job(db)
                    worker_results.append(result)

            except Exception as error:
                worker_errors.append(error)

            finally:
                worker_finished.set()

        worker_thread = Thread(
            target=run_worker,
            daemon=True,
        )

        worker_thread.start()

        # Confirm that the worker has reached the tenant-lock call.
        assert worker_lock_attempted.wait(timeout=10), (
            "The incremental worker never attempted the tenant lock."
        )

        # The worker must not finish while the rebuild owns the lock.
        assert not worker_finished.wait(timeout=0.5), (
            "The worker completed while the rebuild still held "
            "the tenant lock."
        )

    finally:
        # Always release the rebuild, even if an assertion fails.
        builder_manager.release_replace.set()

        if builder_thread is not None:
            builder_thread.join(timeout=20)

        if worker_thread is not None:
            worker_thread.join(timeout=20)

    assert builder_thread is not None
    assert not builder_thread.is_alive(), "Rebuild thread did not finish."
    assert not builder_errors, f"Rebuild failed: {builder_errors}"

    assert worker_thread is not None
    assert not worker_thread.is_alive(), "Worker did not finish."
    assert not worker_errors, f"Worker failed: {worker_errors}"

    assert worker_results == [True]

    # Verify that the incremental job was completed.
    with postgres_sessions() as db:
        completed_job = db.scalar(
            select(IndexSyncJob).where(
                IndexSyncJob.tenant_id == tenant_id,
                IndexSyncJob.product_id == new_product_id,
            )
        )

        assert completed_job is not None
        assert completed_job.status == "completed"
        assert completed_job.attempts == 1

    # Load the final persisted snapshot using a fresh manager.
    verification_manager = IndexManager(
        dimension=4,
        storage_dir=storage_dir,
    )

    verification_manager.load_tenant(tenant_id)

    results = verification_manager.search(
        tenant_id,
        np.asarray(
            [[1.0, 1.0, 0.0, 0.0]],
            dtype=np.float32,
        ),
        k=10,
    )

    indexed_ids = {
        product_id
        for product_id, score in results[0]
    }

    assert indexed_ids == {
        existing_product_id,
        new_product_id,
    }

    # Clean up the test tenant and its database records.
    with postgres_sessions() as db:
        test_tenant = db.get(Tenant, tenant_id)

        if test_tenant is not None:
            db.delete(test_tenant)
            db.commit()
