
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import logging
from uuid import uuid4

import numpy as np
import pytest

from sqlalchemy import create_engine, select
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
    """Generate predictable embeddings without loading a real ML model."""

    dimension = 4

    def __init__(self, should_fail=False, failure_message=None):
        self.should_fail = should_fail
        self.failure_message = failure_message or "Simulated embedding failure"
        self.encoded_texts = []

    def encode(self, texts, batch_size=32):
        if self.should_fail:
            raise RuntimeError(self.failure_message)

        self.encoded_texts.extend(texts)

        embeddings = []

        for text in texts:
            if "Updated" in text:
                embeddings.append([1.0, 0.0, 0.0, 0.0])
            else:
                embeddings.append([0.0, 1.0, 0.0, 0.0])

        return np.asarray(embeddings, dtype=np.float32)


@pytest.fixture
def db_session():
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

    with TestingSession() as session:
        yield session

    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture
def tenant(db_session):
    company = Tenant(
        name="Test Company",
        slug="test-company",
    )

    db_session.add(company)
    db_session.commit()

    return company


@pytest.fixture
def product(db_session, tenant):
    item = Product(
        tenant_id=tenant.id,
        external_id="SKU-001",
        title="Test Product",
        description="Test description",
        category="Electronics",
        subcategory="Accessories",
        price=Decimal("100.50"),
        currency="ETB",
        stock=20,
        is_active=True,
    )

    db_session.add(item)
    db_session.commit()

    return item


@pytest.fixture
def index_manager(tmp_path):
    return IndexManager(
        dimension=4,
        storage_dir=tmp_path / "tenant_indexes",
    )


@pytest.fixture
def embedding_service():
    return FakeEmbeddingService()


@pytest.fixture
def worker(embedding_service, index_manager):
    return IndexSyncWorker(
        embedding_service=embedding_service,
        index_manager=index_manager,
    )


def create_sync_job(db_session, tenant_id, product_id, attempts=0):
    job = IndexSyncJob(
        tenant_id=tenant_id,
        product_id=product_id,
        attempts=attempts,
    )

    db_session.add(job)
    db_session.commit()

    return job


def get_job(db_session, job_id):
    return db_session.get(IndexSyncJob, job_id)


def test_active_product_is_added_to_tenant_index(
    db_session,
    tenant,
    product,
    worker,
    index_manager,
    embedding_service,
):
    job = create_sync_job(db_session, tenant.id, product.id)

    processed = worker.process_next_job(db_session)

    assert processed is True
    assert len(embedding_service.encoded_texts) == 1

    saved_job = get_job(db_session, job.id)

    assert saved_job.status == "completed"
    assert saved_job.processed_at is not None
    assert saved_job.claim_token is None

    assert index_manager.is_tenant_loaded(tenant.id)

    results = index_manager.search(
        tenant.id,
        np.asarray([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32),
        k=1,
    )

    assert results[0][0][0] == product.id


def test_updated_product_embedding_replaces_existing_vector(
    db_session,
    tenant,
    product,
    worker,
    index_manager,
):
    old_embedding = np.asarray(
        [[0.0, 1.0, 0.0, 0.0]],
        dtype=np.float32,
    )

    index_manager.upsert_products(
        tenant.id,
        [product.id],
        old_embedding,
    )

    index_manager.save_tenant(tenant.id)

    product.title = "Updated Product"
    db_session.commit()

    job = create_sync_job(db_session, tenant.id, product.id)

    processed = worker.process_next_job(db_session)

    assert processed is True
    assert get_job(db_session, job.id).status == "completed"

    new_results = index_manager.search(
        tenant.id,
        np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        k=1,
    )

    old_results = index_manager.search(
        tenant.id,
        old_embedding,
        k=1,
    )

    assert new_results[0][0][0] == product.id
    assert new_results[0][0][1] == pytest.approx(1.0)

    assert old_results[0][0][1] == pytest.approx(0.0)


def test_deleted_product_is_removed_from_tenant_index(
    db_session,
    tenant,
    product,
    worker,
    index_manager,
):
    index_manager.upsert_products(
        tenant.id,
        [product.id],
        np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
    )

    index_manager.save_tenant(tenant.id)
    index_manager.unload_tenant(tenant.id)

    product_id = product.id

    db_session.delete(product)
    db_session.commit()

    job = create_sync_job(db_session, tenant.id, product_id)

    processed = worker.process_next_job(db_session)

    assert processed is True
    assert get_job(db_session, job.id).status == "completed"

    results = index_manager.search(
        tenant.id,
        np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        k=1,
    )

    assert results == []


def test_inactive_product_is_removed_from_tenant_index(
    db_session,
    tenant,
    product,
    worker,
    index_manager,
):
    index_manager.upsert_products(
        tenant.id,
        [product.id],
        np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
    )

    index_manager.save_tenant(tenant.id)
    index_manager.unload_tenant(tenant.id)

    product.is_active = False
    db_session.commit()

    job = create_sync_job(db_session, tenant.id, product.id)

    processed = worker.process_next_job(db_session)

    assert processed is True
    assert get_job(db_session, job.id).status == "completed"

    results = index_manager.search(
        tenant.id,
        np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        k=1,
    )

    assert results == []


def test_embedding_failure_schedules_retry(
    db_session,
    tenant,
    product,
    index_manager,
):
    failing_service = FakeEmbeddingService(should_fail=True)

    worker = IndexSyncWorker(
        embedding_service=failing_service,
        index_manager=index_manager,
    )

    job = create_sync_job(db_session, tenant.id, product.id)

    processed = worker.process_next_job(db_session)

    assert processed is True

    saved_job = get_job(db_session, job.id)

    assert saved_job.status == "pending"
    assert saved_job.attempts == 1
    assert saved_job.last_error == INDEX_SYNC_FAILURE_MESSAGE
    assert saved_job.locked_at is None
    assert saved_job.claim_token is None
    assert saved_job.available_at is not None


def test_maximum_attempts_marks_job_failed(
    db_session,
    tenant,
    product,
    index_manager,
):
    failing_service = FakeEmbeddingService(should_fail=True)

    worker = IndexSyncWorker(
        embedding_service=failing_service,
        index_manager=index_manager,
    )

    job = create_sync_job(
        db_session,
        tenant.id,
        product.id,
        attempts=worker.MAX_ATTEMPTS - 1,
    )

    processed = worker.process_next_job(db_session)

    assert processed is True

    saved_job = get_job(db_session, job.id)

    assert saved_job.status == "failed"
    assert saved_job.attempts == worker.MAX_ATTEMPTS
    assert saved_job.last_error == INDEX_SYNC_FAILURE_MESSAGE
    assert saved_job.locked_at is None
    assert saved_job.claim_token is None
    assert saved_job.processed_at is not None


def test_worker_returns_false_when_no_jobs_are_available(
    db_session,
    worker,
):
    processed = worker.process_next_job(db_session)

    assert processed is False


def test_worker_reloads_latest_snapshot_before_synchronizing(
    db_session,
    tenant,
    product,
    worker,
    index_manager,
):
    # Create and save the first version of the tenant index.
    index_manager.upsert_products(
        tenant.id,
        [product.id],
        np.asarray([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32),
    )
    index_manager.save_tenant(tenant.id)

    # Create a second product.
    second_product = Product(
        tenant_id=tenant.id,
        external_id="SKU-002",
        title="Second Product",
        description="Another product",
        category="Electronics",
        subcategory="Accessories",
        price=Decimal("200.00"),
        currency="ETB",
        stock=10,
        is_active=True,
    )

    db_session.add(second_product)
    db_session.commit()

    # Simulate another worker updating the saved index.
    second_manager = IndexManager(
        dimension=4,
        storage_dir=index_manager.storage_dir,
    )

    second_manager.load_tenant(tenant.id)

    second_manager.upsert_products(
        tenant.id,
        [second_product.id],
        np.asarray([[0.0, 0.0, 1.0, 0.0]], dtype=np.float32),
    )

    second_manager.save_tenant(tenant.id)

    # The original manager still has its older in-memory snapshot.
    assert index_manager.is_tenant_loaded(tenant.id)

    # Update the original product and create its sync job.
    product.title = "Updated Product"
    db_session.commit()

    job = create_sync_job(db_session, tenant.id, product.id)

    # Process the job using the original manager.
    assert worker.process_next_job(db_session) is True

    assert get_job(db_session, job.id).status == "completed"

    # Both products must exist after synchronization.
    results = index_manager.search(
        tenant.id,
        np.asarray([[0.0, 0.0, 1.0, 0.0]], dtype=np.float32),
        k=2,
    )

    returned_product_ids = {
        product_id
        for product_id, score in results[0]
    }

    assert second_product.id in returned_product_ids
    assert product.id in returned_product_ids


def test_published_snapshot_is_recovered_when_job_completion_fails(
    db_session,
    tenant,
    product,
    worker,
    index_manager,
    embedding_service,
):
    """
    A snapshot can be published even if the outbox job is not completed.

    A retry must reload that snapshot and safely upsert the same product
    without creating a duplicate vector.
    """

    job = create_sync_job(
        db_session,
        tenant.id,
        product.id,
    )

    original_mark_completed = worker._mark_completed
    completion_attempts = []

    def fail_first_completion(db, job_id, claim_token):
        completion_attempts.append(job_id)

        if len(completion_attempts) == 1:
            raise RuntimeError(
                "Simulated failure after snapshot publication."
            )

        original_mark_completed(db, job_id, claim_token)

    worker._mark_completed = fail_first_completion

    # First attempt: the index is published, but job completion fails.
    assert worker.process_next_job(db_session) is True

    failed_completion_job = get_job(db_session, job.id)

    assert failed_completion_job.status == "pending"
    assert failed_completion_job.attempts == 1
    assert failed_completion_job.locked_at is None
    assert failed_completion_job.claim_token is None

    assert (
        failed_completion_job.last_error
        == INDEX_SYNC_FAILURE_MESSAGE
    )

    # Verify that the snapshot was actually published.
    assert index_manager.is_tenant_loaded(tenant.id)

    persisted_manager = IndexManager(
        dimension=4,
        storage_dir=index_manager.storage_dir,
    )

    persisted_manager.load_tenant(tenant.id)

    persisted_results = persisted_manager.search(
        tenant.id,
        np.asarray([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32),
        k=10,
    )

    assert len(persisted_results[0]) == 1
    assert persisted_results[0][0][0] == product.id

    # Make the retry immediately available instead of waiting 30 seconds.
    failed_completion_job.available_at = (
        datetime.now(timezone.utc) - timedelta(seconds=1)
    )
    db_session.commit()

    # Second attempt: reload the published snapshot and complete the job.
    assert worker.process_next_job(db_session) is True

    completed_job = get_job(db_session, job.id)

    assert completed_job.status == "completed"
    assert completed_job.attempts == 2
    assert completed_job.locked_at is None
    assert completed_job.claim_token is None
    assert completed_job.last_error is None
    assert completed_job.processed_at is not None

    assert len(completion_attempts) == 2
    assert completion_attempts == [job.id, job.id]

    # The product should still have exactly one vector after retry.
    verification_manager = IndexManager(
        dimension=4,
        storage_dir=index_manager.storage_dir,
    )

    verification_manager.load_tenant(tenant.id)

    final_results = verification_manager.search(
        tenant.id,
        np.asarray([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32),
        k=10,
    )

    assert len(final_results[0]) == 1
    assert final_results[0][0][0] == product.id

    # Both attempts should have encoded the product.
    assert len(embedding_service.encoded_texts) == 2


def test_stale_worker_cannot_complete_reclaimed_job(
    db_session,
    tenant,
    product,
    worker,
):
    job = create_sync_job(db_session, tenant.id, product.id)

    claim = worker._claim_next_job(db_session)
    assert claim is not None

    job_id, original_token = claim

    # Simulate another worker taking ownership.
    replacement_token = uuid4()

    job = db_session.get(IndexSyncJob, job_id)
    job.claim_token = replacement_token
    db_session.commit()

    completed = worker._mark_completed(
        db_session,
        job_id,
        original_token,
    )

    assert completed is False

    db_session.refresh(job)

    assert job.status == "processing"
    assert job.claim_token == replacement_token


def test_stale_worker_cannot_record_failure_for_reclaimed_job(
    db_session,
    tenant,
    product,
    worker,
):
    job = create_sync_job(db_session, tenant.id, product.id)

    claim = worker._claim_next_job(db_session)
    assert claim is not None

    job_id, original_token = claim

    # Simulate another worker taking ownership.
    replacement_token = uuid4()

    job = db_session.get(IndexSyncJob, job_id)
    job.claim_token = replacement_token
    db_session.commit()

    recorded = worker._record_failure(
        db_session,
        job_id,
        original_token,
        RuntimeError("Stale worker failure."),
    )

    assert recorded is False

    db_session.refresh(job)

    assert job.status == "processing"
    assert job.claim_token == replacement_token
    assert job.last_error is None


def test_expired_job_at_maximum_attempts_is_permanently_failed(
    db_session,
    tenant,
    product,
    worker,
):
    job = create_sync_job(
        db_session,
        tenant.id,
        product.id,
        attempts=worker.MAX_ATTEMPTS,
    )

    job.status = "processing"
    job.locked_at = (
        datetime.now(timezone.utc)
        - worker.LEASE_TIMEOUT
        - timedelta(seconds=1)
    )
    job.claim_token = uuid4()

    db_session.commit()

    processed = worker.process_next_job(db_session)

    assert processed is False

    db_session.refresh(job)

    assert job.status == "failed"
    assert job.attempts == worker.MAX_ATTEMPTS
    assert job.locked_at is None
    assert job.claim_token is None
    assert job.processed_at is not None
    assert job.last_error == (
        "Job lease expired after maximum attempts."
    )


def test_embedding_exception_details_are_not_persisted_or_logged(
    db_session,
    tenant,
    product,
    index_manager,
    caplog,
):
    secret = "SENSITIVE-EXCEPTION-DETAIL-92841"
    failing_service = FakeEmbeddingService(
        should_fail=True,
        failure_message=f"Database password={secret}",
    )

    worker = IndexSyncWorker(
        embedding_service=failing_service,
        index_manager=index_manager,
    )

    job = create_sync_job(db_session, tenant.id, product.id)

    with caplog.at_level(logging.DEBUG):
        assert worker.process_next_job(db_session) is True

    saved_job = get_job(db_session, job.id)

    assert saved_job.status == "pending"
    assert saved_job.last_error == INDEX_SYNC_FAILURE_MESSAGE

    assert secret not in caplog.text
    assert "Database password=" not in caplog.text
    assert "Traceback" not in caplog.text
    assert "RuntimeError" in caplog.text
    assert str(job.id) in caplog.text

def test_mismatched_job_cannot_access_or_modify_another_tenant_index(
    db_session,
    tenant,
    product,
    worker,
    index_manager,
    embedding_service,
):
    """A job with another tenant's product ID must not cross tenant boundaries."""

    other_tenant = Tenant(
        name="Other Company",
        slug="other-company",
    )

    db_session.add(other_tenant)
    db_session.flush()

    other_product = Product(
        tenant_id=other_tenant.id,
        external_id="OTHER-SKU-001",
        title="Other Tenant Product",
        description="Private product belonging to another tenant",
        category="Electronics",
        price=Decimal("250.00"),
        currency="ETB",
        stock=5,
        is_active=True,
    )

    db_session.add(other_product)
    db_session.commit()

    tenant_embedding = np.asarray(
        [[0.0, 1.0, 0.0, 0.0]],
        dtype=np.float32,
    )

    other_tenant_embedding = np.asarray(
        [[0.0, 0.0, 1.0, 0.0]],
        dtype=np.float32,
    )

    index_manager.upsert_products(
        tenant.id,
        [product.id],
        tenant_embedding,
    )
    index_manager.save_tenant(tenant.id)

    index_manager.upsert_products(
        other_tenant.id,
        [other_product.id],
        other_tenant_embedding,
    )
    index_manager.save_tenant(other_tenant.id)

    # Deliberately create an invalid cross-tenant job.
    job = create_sync_job(
        db_session,
        tenant.id,
        other_product.id,
    )

    assert worker.process_next_job(db_session) is True

    saved_job = get_job(db_session, job.id)

    assert saved_job.status == "completed"
    assert saved_job.claim_token is None

    # The worker must not encode the other tenant's product.
    assert embedding_service.encoded_texts == []

    # Tenant A's own product must remain in Tenant A's index.
    tenant_results = index_manager.search(
        tenant.id,
        tenant_embedding,
        k=1,
    )

    assert tenant_results[0][0][0] == product.id

    # Tenant B's product must remain in Tenant B's index.
    other_tenant_results = index_manager.search(
        other_tenant.id,
        other_tenant_embedding,
        k=1,
    )

    assert other_tenant_results[0][0][0] == other_product.id

    # Verify Tenant B's published snapshot independently.
    verification_manager = IndexManager(
        dimension=4,
        storage_dir=index_manager.storage_dir,
    )

    verification_manager.load_tenant(other_tenant.id)

    persisted_results = verification_manager.search(
        other_tenant.id,
        other_tenant_embedding,
        k=1,
    )

    assert persisted_results[0][0][0] == other_product.id
