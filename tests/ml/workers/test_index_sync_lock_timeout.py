from decimal import Decimal

import numpy as np
import pytest

from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.database.base import Base
from bamo.database.models import IndexSyncJob, Product, Tenant
from bamo.ml.vector_store.index_manager import IndexManager
from bamo.ml.workers.index_sync_worker import (
    INDEX_SYNC_FAILURE_MESSAGE,
    IndexSyncWorker,
)


class FakeEmbeddingService:
    dimension = 4

    def encode(self, texts, batch_size=32):
        return np.asarray(
            [[0.0, 1.0, 0.0, 0.0] for _ in texts],
            dtype=np.float32,
        )


@pytest.fixture
def db_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(bind=engine)

    testing_session = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    with testing_session() as session:
        yield session

    Base.metadata.drop_all(bind=engine)
    engine.dispose()


def test_advisory_lock_timeout_rolls_back_and_schedules_retry(
    db_session,
    tmp_path,
    monkeypatch,
):
    tenant = Tenant(
        name="Lock Timeout Company",
        slug="lock-timeout-company",
    )
    db_session.add(tenant)
    db_session.flush()

    product = Product(
        tenant_id=tenant.id,
        external_id="LOCK-TIMEOUT-001",
        title="Lock Timeout Product",
        description="Test product",
        category="Electronics",
        price=Decimal("100.00"),
        currency="ETB",
        stock=10,
        is_active=True,
    )
    db_session.add(product)
    db_session.flush()

    job = IndexSyncJob(
        tenant_id=tenant.id,
        product_id=product.id,
        attempts=0,
    )
    db_session.add(job)
    db_session.commit()

    index_manager = IndexManager(
        dimension=4,
        storage_dir=tmp_path / "tenant_indexes",
    )

    worker = IndexSyncWorker(
        embedding_service=FakeEmbeddingService(),
        index_manager=index_manager,
    )

    timeout_error = OperationalError(
        "SELECT pg_advisory_xact_lock",
        {},
        RuntimeError("canceling statement due to lock timeout"),
    )

    def simulate_lock_timeout(db, tenant_id):
        raise timeout_error

    monkeypatch.setattr(
        worker,
        "_acquire_tenant_lock",
        simulate_lock_timeout,
    )

    processed = worker.process_next_job(db_session)

    assert processed is True

    saved_job = db_session.get(IndexSyncJob, job.id)

    assert saved_job.status == "pending"
    assert saved_job.attempts == 1
    assert saved_job.last_error == INDEX_SYNC_FAILURE_MESSAGE
    assert saved_job.locked_at is None
    assert saved_job.claim_token is None
    assert saved_job.available_at is not None
    assert saved_job.processed_at is None

    # The worker must not continue to embedding after lock acquisition fails.
    assert not index_manager.is_tenant_loaded(tenant.id)

    # The session must remain usable after rollback and retry scheduling.
    assert db_session.query(IndexSyncJob).filter_by(id=job.id).one()
