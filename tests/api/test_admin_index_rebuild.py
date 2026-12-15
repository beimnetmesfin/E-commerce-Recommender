from decimal import Decimal
from uuid import UUID

import pytest

from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from bamo.main import app
from bamo.database.base import Base
from bamo.database.models import APIKey, Tenant
from bamo.database.models.product import Product
from bamo.database.session import get_db
from bamo.ml.workers.runtime import get_tenant_index_builder


TEST_ADMIN_TOKEN = (
    "test-admin-token-12345678901234567890"
)


class FakeTenantIndexBuilder:
    def __init__(self):
        self.calls = []
        self.should_fail = False

    def build_tenant_index(self, db, tenant_id):
        self.calls.append(tenant_id)

        if self.should_fail:
            raise RuntimeError("Simulated index build failure.")

        return None


@pytest.fixture
def test_engine():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(bind=engine)

    yield engine

    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture
def session_factory(test_engine):
    return sessionmaker(
        bind=test_engine,
        autoflush=False,
        expire_on_commit=False,
    )


@pytest.fixture
def index_builder():
    return FakeTenantIndexBuilder()


@pytest.fixture
def client(session_factory, index_builder):
    def override_get_db():
        db = session_factory()

        try:
            yield db
        finally:
            db.close()

    previous_overrides = app.dependency_overrides.copy()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_tenant_index_builder] = (
        lambda: index_builder
    )

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
    app.dependency_overrides.update(previous_overrides)


@pytest.fixture
def admin_headers(monkeypatch):
    monkeypatch.setenv(
        "ADMIN_API_TOKEN",
        TEST_ADMIN_TOKEN,
    )

    return {
        "Authorization": f"Bearer {TEST_ADMIN_TOKEN}"
    }


def provision_test_tenant(client, headers, slug):
    response = client.post(
        "/api/v1/admin/tenants",
        headers=headers,
        json={
            "name": f"Test Store {slug}",
            "slug": slug,
            "api_key_name": "Test API Key",
        },
    )

    assert response.status_code == 201

    return response.json()


def add_product(
    session_factory,
    tenant_id,
    external_id,
    is_active=True,
):
    with session_factory() as db:
        product = Product(
            tenant_id=UUID(str(tenant_id)),
            external_id=external_id,
            title=f"Product {external_id}",
            description="Test product",
            category="Electronics",
            price=Decimal("100.00"),
            currency="ETB",
            stock=5,
            is_active=is_active,
        )

        db.add(product)
        db.commit()


def test_admin_can_rebuild_tenant_index(
    client,
    admin_headers,
    index_builder,
):
    tenant = provision_test_tenant(
        client,
        admin_headers,
        "rebuild-store",
    )

    response = client.post(
        f"/api/v1/admin/tenants/{tenant['id']}/index/rebuild",
        headers=admin_headers,
    )

    assert response.status_code == 200
    assert response.json() == {
        "tenant_id": tenant["id"],
        "status": "completed",
        "indexed_product_count": 0,
    }

    assert len(index_builder.calls) == 1
    assert str(index_builder.calls[0]) == tenant["id"]


def test_rebuild_counts_only_active_products_for_requested_tenant(
    client,
    admin_headers,
    session_factory,
):
    tenant_a = provision_test_tenant(
        client,
        admin_headers,
        "rebuild-store-a",
    )

    tenant_b = provision_test_tenant(
        client,
        admin_headers,
        "rebuild-store-b",
    )

    add_product(
        session_factory,
        tenant_a["id"],
        "A-ACTIVE",
        is_active=True,
    )

    add_product(
        session_factory,
        tenant_a["id"],
        "A-INACTIVE",
        is_active=False,
    )

    add_product(
        session_factory,
        tenant_b["id"],
        "B-ACTIVE",
        is_active=True,
    )

    response = client.post(
        f"/api/v1/admin/tenants/{tenant_a['id']}/index/rebuild",
        headers=admin_headers,
    )

    assert response.status_code == 200
    assert response.json()["indexed_product_count"] == 1


def test_rebuild_nonexistent_tenant_returns_404(
    client,
    admin_headers,
    index_builder,
):
    response = client.post(
        "/api/v1/admin/tenants/"
        "00000000-0000-0000-0000-000000000001/index/rebuild",
        headers=admin_headers,
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Tenant not found."
    assert index_builder.calls == []


def test_rebuild_inactive_tenant_returns_409(
    client,
    admin_headers,
    index_builder,
):
    tenant = provision_test_tenant(
        client,
        admin_headers,
        "inactive-rebuild-store",
    )

    suspend_response = client.post(
        f"/api/v1/admin/tenants/{tenant['id']}/suspend",
        headers=admin_headers,
    )

    assert suspend_response.status_code == 200

    response = client.post(
        f"/api/v1/admin/tenants/{tenant['id']}/index/rebuild",
        headers=admin_headers,
    )

    assert response.status_code == 409
    assert "inactive tenant" in response.json()["detail"]
    assert index_builder.calls == []


def test_rebuild_failure_returns_500_and_rolls_back(
    client,
    admin_headers,
    session_factory,
    index_builder,
    caplog
):
    tenant = provision_test_tenant(
        client,
        admin_headers,
        "failed-rebuild-store",
    )

    index_builder.should_fail = True

    response = client.post(
        f"/api/v1/admin/tenants/{tenant['id']}/index/rebuild",
        headers=admin_headers,
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Tenant index rebuild failed."
    )

    assert len(index_builder.calls) == 1

    with session_factory() as db:
        product_count = db.scalar(
            select(func.count())
            .select_from(Product)
            .where(
                Product.tenant_id == UUID(tenant["id"])
            )
        )

    assert product_count == 0
    assert "Simulated index build failure." not in caplog.text
    assert "RuntimeError" in caplog.text
    assert tenant["id"] in caplog.text


def test_rebuild_endpoint_requires_admin_token(client):
    response = client.post(
        "/api/v1/admin/tenants/"
        "00000000-0000-0000-0000-000000000001/index/rebuild",
    )

    assert response.status_code == 401