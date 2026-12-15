
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.authentication.api_keys import create_api_key
from bamo.database.base import Base
from bamo.database.models import (
    Customer,
    Event,
    Order,
    OrderItem,
    Product,
    Tenant,
)
from bamo.database.session import get_db
from bamo.database.session import get_db
from bamo.main import app
from bamo.ml.training.build_product_index import (
    build_tenant_product_index,
)
from bamo.ml.user_profiles.builder import UserProfileBuilder
from bamo.ml.vector_store.index_manager import IndexManager
from bamo.recommendation.service import (
    RecommendationService,
    get_recommendation_service,
)


class DeterministicEmbeddingService:
    """
    Lightweight deterministic embeddings for integration tests.

    The real FAISS index, candidate sources, ranking, and orchestration
    remain active. Only the external embedding model is replaced.
    """

    dimension = 3

    def encode(self, texts, batch_size=32):
        vectors = []

        for text in texts:
            normalized = str(text).lower()

            if "fashion" in normalized:
                vector = [0.0, 1.0, 0.0]
            elif "food" in normalized:
                vector = [0.0, 0.0, 1.0]
            else:
                vector = [1.0, 0.0, 0.0]

            vectors.append(vector)

        return np.asarray(vectors, dtype=np.float32)


@pytest.fixture
def db_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(bind=engine)

    testing_session_local = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    session = testing_session_local()

    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def create_tenant(db_session, name, slug):
    tenant = Tenant(
        name=name,
        slug=slug,
        is_active=True,
    )

    db_session.add(tenant)
    db_session.flush()

    return tenant


def create_product(
    db_session,
    tenant_id,
    title,
    category="Electronics",
    stock=10,
):
    product = Product(
        tenant_id=tenant_id,
        external_id=str(uuid4()),
        title=title,
        description=f"Description for {title}",
        category=category,
        subcategory="General",
        price=100,
        currency="ETB",
        stock=stock,
        image_url=None,
        is_active=True,
    )

    db_session.add(product)
    db_session.flush()

    return product


def create_customer(db_session, tenant_id, name):
    customer = Customer(
        tenant_id=tenant_id,
        external_id=str(uuid4()),
        email=f"{uuid4().hex}@example.com",
        display_name=name,
        is_active=True,
    )

    db_session.add(customer)
    db_session.flush()

    return customer


def create_event(
    db_session,
    tenant_id,
    product_id,
    event_type,
    customer_id=None,
):
    event = Event(
        tenant_id=tenant_id,
        product_id=product_id,
        customer_id=customer_id,
        event_type=event_type,
        session_id=uuid4().hex,
        event_metadata={},
        occurred_at=(
            datetime.now(timezone.utc) - timedelta(hours=1)
        ),
    )

    db_session.add(event)
    db_session.flush()

    return event


def create_purchase_order(
    db_session,
    tenant_id,
    customer_id,
    products,
):
    """
    Create one realistic paid order containing the supplied products.

    Each product becomes one order line with a positive quantity.
    """

    now = datetime.now(timezone.utc)
    unit_price = Decimal("100.00")
    subtotal = unit_price * len(products)

    order = Order(
        tenant_id=tenant_id,
        external_id=str(uuid4()),
        customer_id=customer_id,
        status="paid",
        currency="ETB",
        subtotal=subtotal,
        discount_total=Decimal("0.00"),
        tax_total=Decimal("0.00"),
        shipping_total=Decimal("0.00"),
        grand_total=subtotal,
        ordered_at=now,
        paid_at=now,
    )

    db_session.add(order)
    db_session.flush()

    for product in products:
        order_item = OrderItem(
            tenant_id=tenant_id,
            order_id=order.id,
            product_id=product.id,
            external_product_id=product.external_id,
            product_title=product.title,
            sku=None,
            quantity=1,
            unit_price=unit_price,
            discount_total=Decimal("0.00"),
            refunded_quantity=0,
        )

        db_session.add(order_item)

    db_session.flush()

    return order


def create_frequently_bought_together_data(
    db_session,
    tenant_id,
    customer_id,
    target_product,
    companion_products,
):
    """
    Give every companion product support from two distinct paid orders.

    Expected result:
        Each companion product has order_support == 2.
    """

    for companion in companion_products:
        for _ in range(2):
            create_purchase_order(
                db_session=db_session,
                tenant_id=tenant_id,
                customer_id=customer_id,
                products=[target_product, companion],
            )


@pytest.fixture
def integration_environment(db_session, tmp_path):
    # ---------------------------------------------------------
    # 1. Create two independent tenants.
    # ---------------------------------------------------------

    tenant_a = create_tenant(
        db_session,
        "Integration Store A",
        "integration-store-a",
    )

    tenant_b = create_tenant(
        db_session,
        "Integration Store B",
        "integration-store-b",
    )

    api_key_a_record, api_key_a = create_api_key(
        tenant_id=tenant_a.id,
        name="Integration Test A",
    )

    api_key_b_record, api_key_b = create_api_key(
        tenant_id=tenant_b.id,
        name="Integration Test B",
    )

    db_session.add_all(
        [api_key_a_record, api_key_b_record]
    )

    # ---------------------------------------------------------
    # 2. Create tenant-owned customers and products.
    # ---------------------------------------------------------

    customer_a = create_customer(
        db_session,
        tenant_a.id,
        "Customer A",
    )

    customer_b = create_customer(
        db_session,
        tenant_b.id,
        "Customer B",
    )

    # Tenant A catalog.
    a_interacted = create_product(
        db_session,
        tenant_a.id,
        "Electronics A Interacted Product",
    )

    a_product_1 = create_product(
        db_session,
        tenant_a.id,
        "Electronics A Product One",
    )

    a_product_2 = create_product(
        db_session,
        tenant_a.id,
        "Electronics A Product Two",
    )

    # Tenant B catalog.
    b_interacted = create_product(
        db_session,
        tenant_b.id,
        "Electronics B Interacted Product",
    )

    b_product_1 = create_product(
        db_session,
        tenant_b.id,
        "Electronics B Product One",
    )

    b_product_2 = create_product(
        db_session,
        tenant_b.id,
        "Electronics B Product Two",
    )

    # ---------------------------------------------------------
    # 3. Create real customer and anonymous interactions.
    # ---------------------------------------------------------

    create_event(
        db_session,
        tenant_a.id,
        a_interacted.id,
        "view",
        customer_a.id,
    )

    create_event(
        db_session,
        tenant_b.id,
        b_interacted.id,
        "view",
        customer_b.id,
    )

    # Anonymous interactions provide trending signals without
    # adding these products to customer interaction histories.

    for _ in range(4):
        create_event(
            db_session,
            tenant_a.id,
            a_product_1.id,
            "click",
        )

    for _ in range(3):
        create_event(
            db_session,
            tenant_b.id,
            b_product_1.id,
            "click",
        )

    # ---------------------------------------------------------
    # 4. Create real purchase relationships for FBBT.
    # ---------------------------------------------------------

    create_frequently_bought_together_data(
        db_session=db_session,
        tenant_id=tenant_a.id,
        customer_id=customer_a.id,
        target_product=a_interacted,
        companion_products=[a_product_1, a_product_2],
    )

    create_frequently_bought_together_data(
        db_session=db_session,
        tenant_id=tenant_b.id,
        customer_id=customer_b.id,
        target_product=b_interacted,
        companion_products=[b_product_1, b_product_2],
    )

    db_session.commit()

    # ---------------------------------------------------------
    # 5. Build and publish independent tenant index snapshots.
    # ---------------------------------------------------------

    embedding_service = DeterministicEmbeddingService()

    def staging_index_manager_factory(*, dimension):
        assert dimension == embedding_service.dimension

        # Every build receives its own fresh staging manager.
        # Both managers publish into the same storage root, but
        # each tenant has a separate directory and manifest.
        return IndexManager(
            dimension=dimension,
            storage_dir=tmp_path,
        )

    result_a = build_tenant_product_index(
        db=db_session,
        tenant_id=tenant_a.id,
        embedding_service=embedding_service,
        index_manager_factory=staging_index_manager_factory,
    )

    result_b = build_tenant_product_index(
        db=db_session,
        tenant_id=tenant_b.id,
        embedding_service=embedding_service,
        index_manager_factory=staging_index_manager_factory,
    )

    assert result_a.product_count == 3
    assert result_b.product_count == 3

    # Publish each completed staging index.
    # save_tenant writes the FAISS index, mapping, and manifest.
    snapshot_a = result_a.index_manager.save_tenant(
        tenant_a.id
    )

    snapshot_b = result_b.index_manager.save_tenant(
        tenant_b.id
    )

    assert (snapshot_a / "index.faiss").is_file()
    assert (snapshot_a / "mapping.json").is_file()

    assert (snapshot_b / "index.faiss").is_file()
    assert (snapshot_b / "mapping.json").is_file()

    assert (
        tmp_path / str(tenant_a.id) / "manifest.json"
    ).is_file()

    assert (
        tmp_path / str(tenant_b.id) / "manifest.json"
    ).is_file()

    # ---------------------------------------------------------
    # 6. Create a separate runtime index manager.
    # ---------------------------------------------------------

    # This manager starts empty. The real semantic source must
    # load the published tenant snapshots through refresh_tenant().
    index_manager = IndexManager(
        dimension=embedding_service.dimension,
        storage_dir=tmp_path,
    )

    assert not index_manager.is_tenant_loaded(tenant_a.id)
    assert not index_manager.is_tenant_loaded(tenant_b.id)

    # ---------------------------------------------------------
    # 7. Create the actual recommendation service.
    # ---------------------------------------------------------

    session_factory = sessionmaker(
        bind=db_session.get_bind(),
        autoflush=False,
        expire_on_commit=False,
    )

    recommendation_service = RecommendationService(
        embedding_service=embedding_service,
        index_manager=index_manager,
        session_factory=session_factory,
        profile_builder=UserProfileBuilder(
            embedding_service=embedding_service,
        ),
    )

    return {
        "tenant_a": tenant_a,
        "tenant_b": tenant_b,
        "api_key_a": api_key_a,
        "api_key_b": api_key_b,
        "customer_a": customer_a,
        "customer_b": customer_b,
        "a_interacted": a_interacted,
        "a_products": [a_product_1, a_product_2],
        "b_interacted": b_interacted,
        "b_products": [b_product_1, b_product_2],
        "recommendation_service": recommendation_service,
        "index_manager": index_manager,
        "snapshot_a": snapshot_a,
        "snapshot_b": snapshot_b,
    }


@pytest.fixture
def integration_client(
    db_session,
    integration_environment,
):
    def override_get_db():
        yield db_session

    def override_recommendation_service():
        return integration_environment["recommendation_service"]

    app.dependency_overrides[get_db] = override_get_db

    app.dependency_overrides[
        get_recommendation_service
    ] = override_recommendation_service

    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.clear()


def product_ids(response_data):
    return {
        item["product"]["id"]
        for item in response_data["items"]
    }


def contributed_strategies(response_data):
    return {
        contribution["strategy"]
        for item in response_data["items"]
        for contribution in item["contributions"]
    }


def assert_valid_recommendation_response(body, tenant_product_ids):
    assert body["total"] > 0
    assert body["total"] == len(body["items"])

    returned_ids = product_ids(body)

    assert returned_ids
    assert returned_ids.issubset(tenant_product_ids)

    for item in body["items"]:
        assert item["rank"] >= 1
        assert item["score"] >= 0
        assert item["strategy"]
        assert item["contributions"]

        for contribution in item["contributions"]:
            assert contribution["strategy_rank"] >= 1
            assert 0 <= contribution["ranking_score"] <= 1
            assert contribution["fusion_score"] >= 0
            assert contribution["score_type"]

    return returned_ids


def test_real_orchestration_pipeline_is_tenant_isolated(
    integration_client,
    integration_environment,
):
    """
    Exercise the real API-to-recommendation pipeline.

    Covers:
    - Real tenant-owned products and customers.
    - Real customer and anonymous interaction records.
    - Real paid orders and order items for FBBT.
    - Independently built and published tenant FAISS indexes.
    - Runtime loading through published snapshots.
    - Real semantic candidate retrieval.
    - Real similar-product retrieval.
    - Real personalized candidate retrieval.
    - Real trending candidate retrieval.
    - Real frequently-bought-together retrieval.
    - Real cold-start candidate retrieval.
    - Business rules and strategy-specific ranking.
    - Fusion and response serialization.
    - Tenant isolation through the complete pipeline.
    """

    client = integration_client
    data = integration_environment

    tenant_a_ids = {
        str(data["a_interacted"].id),
        *(str(product.id) for product in data["a_products"]),
    }

    tenant_b_ids = {
        str(data["b_interacted"].id),
        *(str(product.id) for product in data["b_products"]),
    }

    all_strategies = [
        "semantic_search",
        "similar_products",
        "personalized",
        "trending",
        "frequently_bought_together",
        "cold_start",
    ]

    # ---------------------------------------------------------
    # 1. Tenant A: execute all six real recommendation sources.
    # ---------------------------------------------------------

    response_a = client.post(
        "/api/v1/recommendations/orchestrate",
        headers={
            "X-API-Key": data["api_key_a"],
        },
        json={
            "strategies": all_strategies,
            "query": "electronics products",
            "product_id": str(data["a_interacted"].id),
            "customer_id": str(data["customer_a"].id),
            "limit": 10,
            "candidate_limit": 20,
            "min_support": 2,
        },
    )

    assert response_a.status_code == 200, response_a.text

    body_a = response_a.json()

    returned_a_ids = assert_valid_recommendation_response(
        body_a,
        tenant_a_ids,
    )

    assert returned_a_ids.isdisjoint(tenant_b_ids)

    # ---------------------------------------------------------
    # 2. Verify all six strategies contributed to Tenant A.
    # ---------------------------------------------------------

    strategies_a = contributed_strategies(body_a)

    assert strategies_a == set(all_strategies)

    # The similar-products source must not recommend its own
    # source product.
    assert str(data["a_interacted"].id) not in {
        item["product"]["id"]
        for item in body_a["items"]
        if item["strategy"] == "similar_products"
    }

    # The FBBT source must return products bought alongside
    # the selected product.
    fbbt_a_ids = {
        item["product"]["id"]
        for item in body_a["items"]
        if any(
            contribution["strategy"] == "frequently_bought_together"
        for contribution in item["contributions"])
    }

    assert fbbt_a_ids
    assert fbbt_a_ids.issubset(
        {
            str(product.id)
            for product in data["a_products"]
        }
    )

    # ---------------------------------------------------------
    # 3. Personalized-only request excludes interacted items.
    # ---------------------------------------------------------

    personalized_response = client.post(
        "/api/v1/recommendations/orchestrate",
        headers={
            "X-API-Key": data["api_key_a"],
        },
        json={
            "strategies": ["personalized"],
            "customer_id": str(data["customer_a"].id),
            "limit": 10,
            "candidate_limit": 20,
        },
    )

    assert personalized_response.status_code == 200, (
        personalized_response.text
    )

    personalized_ids = product_ids(
        personalized_response.json()
    )

    assert str(data["a_interacted"].id) not in personalized_ids
    assert personalized_ids.issubset(tenant_a_ids)
    assert personalized_ids.isdisjoint(tenant_b_ids)

    # ---------------------------------------------------------
    # 4. Tenant B: execute all six strategies independently.
    # ---------------------------------------------------------

    response_b = client.post(
        "/api/v1/recommendations/orchestrate",
        headers={
            "X-API-Key": data["api_key_b"],
        },
        json={
            "strategies": all_strategies,
            "query": "electronics products",
            "product_id": str(data["b_interacted"].id),
            "customer_id": str(data["customer_b"].id),
            "limit": 10,
            "candidate_limit": 20,
            "min_support": 2,
        },
    )

    assert response_b.status_code == 200, response_b.text

    body_b = response_b.json()

    returned_b_ids = assert_valid_recommendation_response(
        body_b,
        tenant_b_ids,
    )

    assert returned_b_ids.isdisjoint(tenant_a_ids)

    strategies_b = contributed_strategies(body_b)

    assert strategies_b == set(all_strategies)

    # Verify Tenant B's FBBT results contain only its own
    # companion products.
    fbbt_b_ids = {
        item["product"]["id"]
        for item in body_b["items"]
        if any(
            contribution["strategy"] == "frequently_bought_together"
            for contribution in item["contributions"]
        )
    }

    assert fbbt_b_ids
    assert fbbt_b_ids.issubset(
        {
            str(product.id)
            for product in data["b_products"]
        }
    )

    # ---------------------------------------------------------
    # 5. Tenant A cannot use Tenant B's customer ID.
    # ---------------------------------------------------------

    cross_tenant_customer_response = client.post(
        "/api/v1/recommendations/orchestrate",
        headers={
            "X-API-Key": data["api_key_a"],
        },
        json={
            "strategies": ["personalized"],
            "customer_id": str(data["customer_b"].id),
        },
    )

    assert cross_tenant_customer_response.status_code == 404

    # ---------------------------------------------------------
    # 6. Both tenant indexes are independently loaded.
    # ---------------------------------------------------------

    assert data["index_manager"].is_tenant_loaded(
        data["tenant_a"].id
    )

    assert data["index_manager"].is_tenant_loaded(
        data["tenant_b"].id
    )

    assert data["index_manager"].get_product_count(
        data["tenant_a"].id
    ) == 3

    assert data["index_manager"].get_product_count(
        data["tenant_b"].id
    ) == 3
