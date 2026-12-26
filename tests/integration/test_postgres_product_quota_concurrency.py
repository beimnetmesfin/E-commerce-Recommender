import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4
from decimal import Decimal

import pytest

from sqlalchemy import create_engine, func, select, text, delete
from sqlalchemy.orm import sessionmaker

from bamo.catalog.service import (
    create_product,
    TenantQuotaExceededError,
)
from bamo.database.models import Tenant, Product, IndexSyncJob


@pytest.fixture
def postgres_sessions():
    """Create independent sessions against the dedicated test database."""

    database_url = os.getenv("BAMO_TEST_DATABASE_URL")

    if not database_url:
        pytest.skip(
            "Set BAMO_TEST_DATABASE_URL to run PostgreSQL "
            "product quota concurrency tests."
        )

    engine = create_engine(
        database_url,
        pool_size=3,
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
                    "Safety check failed: product quota concurrency "
                    "tests must run against bamo_test."
                )

        session_factory = sessionmaker(
            bind=engine,
            autoflush=False,
            expire_on_commit=False,
        )

        yield session_factory

    finally:
        engine.dispose()


def test_concurrent_product_creation_respects_tenant_quota(
    postgres_sessions,
):
    """Only one concurrent create succeeds when tenant quota is one."""

    tenant_id = uuid4()
    tenant_slug = f"quota-concurrency-{tenant_id.hex}"

    start_barrier = Barrier(2)

    def product_data(external_id):
        return {
            "external_id": external_id,
            "title": "Concurrent Quota Test Product",
            "description": "PostgreSQL quota concurrency integration test",
            "category": "Testing",
            "subcategory": "Concurrency",
            "price": Decimal("10.00"),
            "currency": "ETB",
            "stock": 1,
        }

    with postgres_sessions() as db:
        tenant = Tenant(
            id=tenant_id,
            name="Product Quota Concurrency Test",
            slug=tenant_slug,
            max_products=1,
        )

        db.add(tenant)
        db.commit()

    def attempt_create(external_id):
        """Run one create using a separate database session."""

        with postgres_sessions() as db:
            start_barrier.wait(timeout=15)

            try:
                product = create_product(
                    db=db,
                    tenant_id=tenant_id,
                    product_data=product_data(external_id),
                )

                return ("created", product.id)

            except TenantQuotaExceededError:
                return ("quota_rejected", None)

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(
                attempt_create,
                "CONCURRENT-SKU-001",
            )
            second = executor.submit(
                attempt_create,
                "CONCURRENT-SKU-002",
            )

            results = [
                first.result(timeout=30),
                second.result(timeout=30),
            ]

        assert sum(
            result[0] == "created"
            for result in results
        ) == 1

        assert sum(
            result[0] == "quota_rejected"
            for result in results
        ) == 1

        with postgres_sessions() as db:
            product_count = db.scalar(
                select(func.count())
                .select_from(Product)
                .where(Product.tenant_id == tenant_id)
            )

            job_count = db.scalar(
                select(func.count())
                .select_from(IndexSyncJob)
                .where(IndexSyncJob.tenant_id == tenant_id)
            )

            stored_tenant = db.get(Tenant, tenant_id)

            assert product_count == 1
            assert job_count == 1
            assert stored_tenant is not None
            assert stored_tenant.recommendation_cache_generation == 1

    finally:
        # Clean only the uniquely identified test tenant's records.
        with postgres_sessions() as db:
            db.execute(
                delete(IndexSyncJob).where(
                    IndexSyncJob.tenant_id == tenant_id
                )
            )

            db.execute(
                delete(Product).where(
                    Product.tenant_id == tenant_id
                )
            )

            db.execute(
                delete(Tenant).where(
                    Tenant.id == tenant_id
                )
            )

            db.commit()
