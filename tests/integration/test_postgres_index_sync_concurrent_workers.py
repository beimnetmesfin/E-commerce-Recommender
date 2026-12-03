
import os
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from threading import Event, Thread
from uuid import uuid4

import numpy as np
import pytest

from sqlalchemy import delete, create_engine, text
from sqlalchemy.orm import sessionmaker

from bamo.database.models import IndexSyncJob, Product, Tenant
from bamo.ml.vector_store.index_manager import IndexManager
from bamo.ml.workers.index_sync_worker import IndexSyncWorker


class FakeEmbeddingService:
    """Return predictable embeddings without loading an ML model."""

    dimension = 4

    def __init__(self, block_event=None, continue_event=None):
        self.block_event = block_event
        self.continue_event = continue_event

    def encode(self, texts, batch_size=32):
        if self.block_event is not None:
            self.block_event.set()

            if not self.continue_event.wait(timeout=15):
                raise TimeoutError(
                    "Test did not release the first worker."
                )

        embeddings = []

        for product_text in texts:
            if "First Concurrent Product" in product_text:
                embeddings.append([1.0, 0.0, 0.0, 0.0])

            elif "Second Concurrent Product" in product_text:
                embeddings.append([0.0, 1.0, 0.0, 0.0])

            else:
                raise ValueError("Unexpected product text.")

        return np.asarray(embeddings, dtype=np.float32)


@pytest.fixture
def postgres_sessions():
    """Provide independent PostgreSQL sessions for concurrency tests."""

    database_url = os.getenv("BAMO_TEST_DATABASE_URL")

    if not database_url:
        pytest.skip(
            "BAMO_TEST_DATABASE_URL is not configured."
        )

    engine = create_engine(
        database_url,
        pool_size=4,
        max_overflow=0,
        pool_pre_ping=True,
    )

    try:
        with engine.connect() as connection:
            database_name = connection.execute(
                text("SELECT current_database()")
            ).scalar_one()

            if database_name != "bamo_test":
                pytest.fail(
                    "Concurrency tests must run against bamo_test."
                )

        SessionFactory = sessionmaker(
            bind=engine,
            autoflush=False,
            expire_on_commit=False,
        )

        yield SessionFactory

    finally:
        engine.dispose()


def test_two_workers_preserve_both_products_in_shared_tenant_index(
    postgres_sessions,
    tmp_path,
):
    """
    Verify that concurrent workers cannot overwrite each other's
    FAISS updates for the same tenant.
    """

    tenant_id = uuid4()
    first_product_id = uuid4()
    second_product_id = uuid4()

    now = datetime.now(timezone.utc)

    first_worker_entered_embedding = Event()
    release_first_worker = Event()
    second_worker_attempting_lock = Event()
    worker_b_finished = Event()

    worker_errors = []

    storage_dir = tmp_path / "shared_tenant_indexes"

    first_thread = None
    second_thread = None

    try:
        # ---------------------------------------------------------
        # 1. Create the tenant first.
        # ---------------------------------------------------------

        with postgres_sessions() as db:
            tenant = Tenant(
                id=tenant_id,
                name="Concurrent Test Company",
                slug=f"concurrent-test-{tenant_id.hex}",
            )

            db.add(tenant)
            db.commit()

        # ---------------------------------------------------------
        # 2. Create both products after the tenant exists.
        # ---------------------------------------------------------

        with postgres_sessions() as db:
            first_product = Product(
                id=first_product_id,
                tenant_id=tenant_id,
                external_id="CONCURRENT-001",
                title="First Concurrent Product",
                description="First test product",
                category="Electronics",
                price=Decimal("100.00"),
                currency="ETB",
                stock=10,
                is_active=True,
            )

            second_product = Product(
                id=second_product_id,
                tenant_id=tenant_id,
                external_id="CONCURRENT-002",
                title="Second Concurrent Product",
                description="Second test product",
                category="Electronics",
                price=Decimal("200.00"),
                currency="ETB",
                stock=10,
                is_active=True,
            )

            db.add_all([
                first_product,
                second_product,
            ])

            db.commit()

        # ---------------------------------------------------------
        # 3. Create both synchronization jobs.
        # ---------------------------------------------------------

        with postgres_sessions() as db:
            first_job = IndexSyncJob(
                tenant_id=tenant_id,
                product_id=first_product_id,
                status="pending",
                attempts=0,
                available_at=now - timedelta(seconds=1),
                created_at=now,
            )

            second_job = IndexSyncJob(
                tenant_id=tenant_id,
                product_id=second_product_id,
                status="pending",
                attempts=0,
                available_at=now - timedelta(seconds=1),
                created_at=now + timedelta(seconds=1),
            )

            db.add_all([
                first_job,
                second_job,
            ])

            db.commit()

            first_job_id = first_job.id
            second_job_id = second_job.id

        # ---------------------------------------------------------
        # 4. Create two independent index managers.
        # ---------------------------------------------------------

        first_manager = IndexManager(
            dimension=4,
            storage_dir=storage_dir,
        )

        second_manager = IndexManager(
            dimension=4,
            storage_dir=storage_dir,
        )

        first_worker = IndexSyncWorker(
            embedding_service=FakeEmbeddingService(
                block_event=first_worker_entered_embedding,
                continue_event=release_first_worker,
            ),
            index_manager=first_manager,
        )

        class TrackingWorker(IndexSyncWorker):

            def _acquire_tenant_lock(self, db, tenant_id):
                second_worker_attempting_lock.set()

                super()._acquire_tenant_lock(
                    db,
                    tenant_id,
                )

        second_worker = TrackingWorker(
            embedding_service=FakeEmbeddingService(),
            index_manager=second_manager,
        )

        worker_results = {}

        # ---------------------------------------------------------
        # 5. Define independent worker execution functions.
        # ---------------------------------------------------------

        def run_first_worker():
            try:
                with postgres_sessions() as db:
                    worker_results["first"] = (
                        first_worker.process_next_job(db)
                    )

            except Exception as error:
                worker_errors.append(error)

        def run_second_worker():
            try:
                with postgres_sessions() as db:
                    worker_results["second"] = (
                        second_worker.process_next_job(db)
                    )

            except Exception as error:
                worker_errors.append(error)

            finally:
                worker_b_finished.set()

        first_thread = Thread(
            target=run_first_worker,
            daemon=True,
        )

        second_thread = Thread(
            target=run_second_worker,
            daemon=True,
        )

        # ---------------------------------------------------------
        # 6. Start Worker A and pause it during embedding.
        # ---------------------------------------------------------

        first_thread.start()

        assert first_worker_entered_embedding.wait(timeout=10), (
            "Worker A did not reach the embedding stage."
        )

        # ---------------------------------------------------------
        # 7. Start Worker B while Worker A holds the tenant lock.
        # ---------------------------------------------------------

        second_thread.start()

        assert second_worker_attempting_lock.wait(timeout=10), (
            "Worker B did not attempt to acquire the tenant lock."
        )

        assert not worker_b_finished.wait(timeout=0.5), (
            "Worker B finished while Worker A still held "
            "the tenant lock."
        )

        # ---------------------------------------------------------
        # 8. Release Worker A and wait for both workers.
        # ---------------------------------------------------------

        release_first_worker.set()

        first_thread.join(timeout=15)
        second_thread.join(timeout=15)

        assert not first_thread.is_alive(), (
            "Worker A did not finish."
        )

        assert not second_thread.is_alive(), (
            "Worker B did not finish."
        )

        assert not worker_errors, (
            f"Worker errors occurred: {worker_errors}"
        )

        assert worker_results == {
            "first": True,
            "second": True,
        }

        # ---------------------------------------------------------
        # 9. Verify both synchronization jobs completed.
        # ---------------------------------------------------------

        with postgres_sessions() as db:
            first_saved_job = db.get(
                IndexSyncJob,
                first_job_id,
            )

            second_saved_job = db.get(
                IndexSyncJob,
                second_job_id,
            )

            assert first_saved_job.status == "completed"
            assert second_saved_job.status == "completed"

        # ---------------------------------------------------------
        # 10. Load the final persisted snapshot independently.
        # ---------------------------------------------------------

        verification_manager = IndexManager(
            dimension=4,
            storage_dir=storage_dir,
        )

        verification_manager.load_tenant(tenant_id)

        results = verification_manager.search(
            tenant_id,
            np.asarray(
                [[1.0, 0.0, 0.0, 0.0]],
                dtype=np.float32,
            ),
            k=2,
        )

        returned_product_ids = {
            product_id
            for product_id, score in results[0]
        }

        assert returned_product_ids == {
            first_product_id,
            second_product_id,
        }

    finally:
        # ---------------------------------------------------------
        # 11. Release blocked workers and wait for their completion.
        # ---------------------------------------------------------

        release_first_worker.set()

        if first_thread is not None and first_thread.is_alive():
            first_thread.join(timeout=15)

        if second_thread is not None and second_thread.is_alive():
            second_thread.join(timeout=15)

        # ---------------------------------------------------------
        # 12. Remove only this test's tenant and dependent records.
        # ---------------------------------------------------------

        with postgres_sessions() as db:
            db.execute(
                delete(Tenant).where(
                    Tenant.id == tenant_id
                )
            )

            db.commit()
