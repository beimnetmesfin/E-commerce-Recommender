from decimal import Decimal

import pytest
from sqlalchemy import create_engine, event, select, func
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.catalog.service import (
    create_product,
    update_product,
    delete_product,
)
from bamo.database.base import Base
from bamo.database.models.index_sync_job import IndexSyncJob
from bamo.database.models.product import Product
from bamo.database.models.tenant import Tenant


@pytest.fixture
def db_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(connection, record):
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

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


@pytest.fixture
def tenant(db_session):
    company = Tenant(
        name="Test Company",
        slug="test-company",
    )

    db_session.add(company)
    db_session.commit()

    return company


def product_data():
    return {
        "external_id": "SKU-001",
        "title": "Test Product",
        "description": "Test description",
        "category": "Electronics",
        "subcategory": "Accessories",
        "price": Decimal("100.50"),
        "currency": "ETB",
        "stock": 20,
    }


def get_jobs(db_session, tenant_id, product_id):
    return db_session.scalars(
        select(IndexSyncJob).where(
            IndexSyncJob.tenant_id == tenant_id,
            IndexSyncJob.product_id == product_id,
        )
    ).all()


def test_create_product_creates_pending_sync_job(
    db_session,
    tenant,
):
    product = create_product(
        db_session,
        tenant.id,
        product_data(),
    )

    jobs = get_jobs(
        db_session,
        tenant.id,
        product.id,
    )

    assert len(jobs) == 1
    assert jobs[0].status == "pending"
    assert jobs[0].attempts == 0


def test_update_product_creates_sync_job(
    db_session,
    tenant,
):
    product = create_product(
        db_session,
        tenant.id,
        product_data(),
    )

    # Remove the creation job to isolate the update operation.
    db_session.query(IndexSyncJob).delete()
    db_session.commit()

    update_product(
        db_session,
        tenant.id,
        product.id,
        {"title": "Updated Product"},
    )

    jobs = get_jobs(
        db_session,
        tenant.id,
        product.id,
    )

    assert len(jobs) == 1
    assert jobs[0].status == "pending"


def test_delete_product_creates_job_after_product_deletion(
    db_session,
    tenant,
):
    product = create_product(
        db_session,
        tenant.id,
        product_data(),
    )

    product_id = product.id

    # Remove the creation job to isolate the deletion operation.
    db_session.query(IndexSyncJob).delete()
    db_session.commit()

    delete_product(
        db_session,
        tenant.id,
        product_id,
    )

    deleted_product = db_session.scalar(
        select(Product).where(Product.id == product_id)
    )

    jobs = get_jobs(
        db_session,
        tenant.id,
        product_id,
    )

    assert deleted_product is None
    assert len(jobs) == 1
    assert jobs[0].status == "pending"


def test_failed_outbox_enqueue_rolls_back_product_creation(
    db_session,
    tenant,
    monkeypatch,
):
    import bamo.catalog.service as product_service

    original_enqueue = product_service._enqueue_index_sync

    def failing_enqueue(db, tenant_id, product_id):
        original_enqueue(db, tenant_id, product_id)
        raise RuntimeError("Simulated outbox failure")

    monkeypatch.setattr(
        product_service,
        "_enqueue_index_sync",
        failing_enqueue,
    )

    with pytest.raises(RuntimeError, match="Simulated outbox failure"):
        create_product(
            db_session,
            tenant.id,
            product_data(),
        )

    product_count = db_session.scalar(
        select(func.count()).select_from(Product)
    )

    job_count = db_session.scalar(
        select(func.count()).select_from(IndexSyncJob)
    )

    assert product_count == 0
    assert job_count == 0


def test_failed_outbox_enqueue_rolls_back_product_update(
    db_session,
    tenant,
    monkeypatch,
):
    import bamo.catalog.service as product_service

    product = create_product(
        db_session,
        tenant.id,
        product_data(),
    )

    product_id = product.id

    # Remove the creation job to isolate the update operation.
    db_session.query(IndexSyncJob).delete()
    db_session.commit()

    original_enqueue = product_service._enqueue_index_sync

    def failing_enqueue(db, tenant_id, product_id):
        original_enqueue(db, tenant_id, product_id)
        raise RuntimeError("Simulated outbox failure")

    monkeypatch.setattr(
        product_service,
        "_enqueue_index_sync",
        failing_enqueue,
    )

    with pytest.raises(RuntimeError, match="Simulated outbox failure"):
        update_product(
            db_session,
            tenant.id,
            product_id,
            {"title": "Updated Product"},
        )

    persisted_product = db_session.scalar(
        select(Product).where(
            Product.id == product_id,
            Product.tenant_id == tenant.id,
        )
    )

    jobs = get_jobs(
        db_session,
        tenant.id,
        product_id,
    )

    assert persisted_product is not None
    assert persisted_product.title == "Test Product"
    assert jobs == []


def test_failed_outbox_enqueue_rolls_back_product_deletion(
    db_session,
    tenant,
    monkeypatch,
):
    import bamo.catalog.service as product_service

    product = create_product(
        db_session,
        tenant.id,
        product_data(),
    )

    product_id = product.id

    # Remove the creation job to isolate the deletion operation.
    db_session.query(IndexSyncJob).delete()
    db_session.commit()

    original_enqueue = product_service._enqueue_index_sync

    def failing_enqueue(db, tenant_id, product_id):
        original_enqueue(db, tenant_id, product_id)
        raise RuntimeError("Simulated outbox failure")

    monkeypatch.setattr(
        product_service,
        "_enqueue_index_sync",
        failing_enqueue,
    )

    with pytest.raises(RuntimeError, match="Simulated outbox failure"):
        delete_product(
            db_session,
            tenant.id,
            product_id,
        )

    persisted_product = db_session.scalar(
        select(Product).where(
            Product.id == product_id,
            Product.tenant_id == tenant.id,
        )
    )

    jobs = get_jobs(
        db_session,
        tenant.id,
        product_id,
    )

    assert persisted_product is not None
    assert persisted_product.title == "Test Product"
    assert jobs == []
