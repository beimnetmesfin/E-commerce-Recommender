
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from threading import Event, Thread
from uuid import uuid4

import numpy as np
import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.database.base import Base
from bamo.database.models import IndexSyncJob, Product, Tenant
from bamo.ml.vector_store.index_manager import IndexManager
from bamo.ml.workers.index_sync_worker import IndexSyncWorker


class FakeEmbeddingService:
    dimension = 4

    def encode(self, texts, batch_size=32):
        return np.asarray(
            [[1.0, 0.0, 0.0, 0.0] for _ in texts],
            dtype=np.float32,
        )


@pytest.fixture
def lease_environment(tmp_path):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(bind=engine)

    TestingSession = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    with TestingSession() as db:
        tenant = Tenant(
            name="Lease Test Company",
            slug="lease-test-company",
        )
        db.add(tenant)
        db.commit()

        product = Product(
            tenant_id=tenant.id,
            external_id="LEASE-001",
            title="Lease Test Product",
            description="Product for lease tests",
            category="Electronics",
            subcategory="Accessories",
            price=Decimal("100.00"),
            currency="ETB",
            stock=10,
            is_active=True,
        )
        db.add(product)
        db.commit()

        job = IndexSyncJob(
            tenant_id=tenant.id,
            product_id=product.id,
        )
        db.add(job)
        db.commit()

        index_manager = IndexManager(
            dimension=4,
            storage_dir=tmp_path / "tenant_indexes",
        )

        worker = IndexSyncWorker(
            embedding_service=FakeEmbeddingService(),
            index_manager=index_manager,
            session_factory=TestingSession,
        )

        yield {
            "db": db,
            "session_factory": TestingSession,
            "worker": worker,
            "job": job,
        }

    Base.metadata.drop_all(bind=engine)
    engine.dispose()


def test_worker_successfully_renews_owned_job_lease(
    lease_environment,
):
    db = lease_environment["db"]
    worker = lease_environment["worker"]
    job = lease_environment["job"]

    claim = worker._claim_next_job(db)

    assert claim is not None

    job_id, claim_token = claim

    db.refresh(job)

    original_locked_at = job.locked_at

    renewed = worker._renew_lease(
        job_id,
        claim_token,
    )

    assert renewed is True

    db.refresh(job)

    assert job.status == "processing"
    assert job.claim_token == claim_token
    assert job.locked_at is not None
    assert job.locked_at >= original_locked_at


def test_stale_worker_cannot_renew_reclaimed_job_lease(
    lease_environment,
):
    db = lease_environment["db"]
    worker = lease_environment["worker"]
    job = lease_environment["job"]

    claim = worker._claim_next_job(db)

    assert claim is not None

    job_id, original_token = claim

    replacement_token = uuid4()
    replacement_locked_at = (
        datetime.now(timezone.utc) - timedelta(minutes=2)
    )

    job.claim_token = replacement_token
    job.locked_at = replacement_locked_at
    db.commit()

    renewed = worker._renew_lease(
        job_id,
        original_token,
    )

    assert renewed is False

    db.refresh(job)

    assert job.status == "processing"
    assert job.claim_token == replacement_token


def test_heartbeat_detects_lost_job_ownership(
    lease_environment,
    monkeypatch,
):
    db = lease_environment["db"]
    worker = lease_environment["worker"]
    job = lease_environment["job"]

    claim = worker._claim_next_job(db)

    assert claim is not None

    job_id, original_token = claim

    # Simulate another worker reclaiming the job.
    job.claim_token = uuid4()
    db.commit()

    stop_event = Event()
    lease_lost = Event()

    # Use a short interval so the heartbeat test runs quickly.
    monkeypatch.setattr(
        worker,
        "LEASE_RENEWAL_INTERVAL_SECONDS",
        0.01,
    )

    heartbeat_thread = Thread(
        target=worker._lease_heartbeat_loop,
        args=(
            job_id,
            original_token,
            stop_event,
            lease_lost,
        ),
        daemon=True,
    )

    heartbeat_thread.start()

    try:
        assert lease_lost.wait(timeout=2) is True
    finally:
        stop_event.set()
        heartbeat_thread.join(timeout=2)

    assert not heartbeat_thread.is_alive()
    assert lease_lost.is_set()

    db.refresh(job)

    assert job.status == "processing"
    assert job.claim_token != original_token
