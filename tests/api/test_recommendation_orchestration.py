
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from bamo.main import app
from bamo.database.base import Base
from bamo.database.session import get_db
from bamo.database.models.tenant import Tenant
from bamo.database.models.product import Product
from bamo.database.models.customer import Customer
from bamo.authentication.api_keys import create_api_key
from bamo.recommendation.service import get_recommendation_service
from bamo.recommendation.candidate_generation.candidate import (
    CandidateScoreType,
    CandidateStrategy,
    RecommendationCandidate,
)
from bamo.recommendation.orchestration.schemas import (
    StrategyContribution,
)


class FakeRecommendationService:
    def __init__(self):
        self.candidates = {}
        self.calls = []
        self.orchestration_calls = []
        self.raise_index_error = False

    def _retrieve(self, strategy, **kwargs):
        self.calls.append(
            {
                "strategy": strategy,
                **kwargs,
            }
        )

        if self.raise_index_error:
            from bamo.recommendation.service import (
                RecommendationIndexNotReadyError,
            )

            raise RecommendationIndexNotReadyError(
                "Index unavailable"
            )

        return self.candidates.get(strategy, [])

    def retrieve_candidates_with_metadata(self, **kwargs):
        return self._retrieve(
            CandidateStrategy.SEMANTIC_SEARCH,
            **kwargs,
        )

    def retrieve_similar_products_with_metadata(self, **kwargs):
        return self._retrieve(
            CandidateStrategy.SIMILAR_PRODUCTS,
            **kwargs,
        )

    def retrieve_personalized_products_with_metadata(self, **kwargs):
        return self._retrieve(
            CandidateStrategy.PERSONALIZED,
            **kwargs,
        )

    def retrieve_trending_products_with_metadata(self, **kwargs):
        return self._retrieve(
            CandidateStrategy.TRENDING,
            **kwargs,
        )

    def retrieve_frequently_bought_together_with_metadata(
        self,
        **kwargs,
    ):
        return self._retrieve(
            CandidateStrategy.FREQUENTLY_BOUGHT_TOGETHER,
            **kwargs,
        )

    def retrieve_cold_start_products_with_metadata(self, **kwargs):
        return self._retrieve(
            CandidateStrategy.COLD_START,
            **kwargs,
        )

    def orchestrate_candidates(self, candidates, context):
        self.orchestration_calls.append(
            {
                "candidates": candidates,
                "context": context,
            }
        )

        contributions = tuple(
            StrategyContribution(
                candidate=candidate,
                strategy=candidate.strategy,
                strategy_rank=1,
                ranking_score=0.9,
                fusion_score=0.01,
            )
            for candidate in candidates
        )

        recommendations = []

        if candidates:
            recommendations.append(
                SimpleNamespace(
                    candidate=candidates[0],
                    score=sum(
                        contribution.fusion_score
                        for contribution in contributions
                    ),
                    rank=1,
                    contributions=contributions,
                )
            )

        return SimpleNamespace(
            recommendations=tuple(recommendations),
            total_excluded=0,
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


@pytest.fixture
def client(db_session):
    def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


@pytest.fixture
def two_tenants_api_keys(db_session):
    tenant_a = Tenant(
        name="Electronics Store",
        slug=f"electronics-{uuid4().hex[:8]}",
    )

    tenant_b = Tenant(
        name="Fashion Store",
        slug=f"fashion-{uuid4().hex[:8]}",
    )

    db_session.add_all([tenant_a, tenant_b])
    db_session.flush()

    api_key_a, raw_key_a = create_api_key(
        tenant_id=tenant_a.id,
        name="Electronics API Key",
    )

    api_key_b, raw_key_b = create_api_key(
        tenant_id=tenant_b.id,
        name="Fashion API Key",
    )

    db_session.add_all([api_key_a, api_key_b])
    db_session.commit()

    return tenant_a, raw_key_a, tenant_b, raw_key_b


@pytest.fixture
def recommendation_service(client):
    fake_service = FakeRecommendationService()

    app.dependency_overrides[
        get_recommendation_service
    ] = lambda: fake_service

    return fake_service


def create_product(db_session, tenant_id, title="Test Product"):
    product = Product(
        tenant_id=tenant_id,
        external_id=str(uuid4()),
        title=title,
        description="Test description",
        category="Electronics",
        subcategory="Accessories",
        price=100,
        currency="ETB",
        stock=10,
        is_active=True,
    )

    db_session.add(product)
    db_session.flush()

    return product


def create_customer(db_session, tenant_id):
    customer = Customer(
        tenant_id=tenant_id,
        external_id=str(uuid4()),
        email=f"{uuid4().hex}@example.com",
        display_name="Test Customer",
        is_active=True,
    )

    db_session.add(customer)
    db_session.flush()

    return customer


def make_candidate(product, strategy):
    score_types = {
        CandidateStrategy.SEMANTIC_SEARCH:
            CandidateScoreType.SIMILARITY,
        CandidateStrategy.SIMILAR_PRODUCTS:
            CandidateScoreType.SIMILARITY,
        CandidateStrategy.PERSONALIZED:
            CandidateScoreType.SIMILARITY,
        CandidateStrategy.TRENDING:
            CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE,
        CandidateStrategy.FREQUENTLY_BOUGHT_TOGETHER:
            CandidateScoreType.DISTINCT_ELIGIBLE_ORDER_SUPPORT,
        CandidateStrategy.COLD_START:
            CandidateScoreType.UNSCORED,
    }

    raw_scores = {
        CandidateStrategy.SEMANTIC_SEARCH: 0.95,
        CandidateStrategy.SIMILAR_PRODUCTS: 0.90,
        CandidateStrategy.PERSONALIZED: 0.88,
        CandidateStrategy.TRENDING: 15,
        CandidateStrategy.FREQUENTLY_BOUGHT_TOGETHER: 5,
        CandidateStrategy.COLD_START: None,
    }

    return RecommendationCandidate(
        product=product,
        strategy=strategy,
        raw_score=raw_scores[strategy],
        score_type=score_types[strategy],
        metadata={},
    )


def test_orchestration_combines_selected_strategies(
    client,
    db_session,
    two_tenants_api_keys,
    recommendation_service,
):
    tenant_a, raw_key_a, _, _ = two_tenants_api_keys

    product = create_product(
        db_session,
        tenant_a.id,
        "Popular Headphones",
    )

    semantic_candidate = make_candidate(
        product,
        CandidateStrategy.SEMANTIC_SEARCH,
    )
    trending_candidate = make_candidate(
        product,
        CandidateStrategy.TRENDING,
    )

    recommendation_service.candidates[
        CandidateStrategy.SEMANTIC_SEARCH
    ] = [semantic_candidate]

    recommendation_service.candidates[
        CandidateStrategy.TRENDING
    ] = [trending_candidate]

    response = client.post(
        "/api/v1/recommendations/orchestrate",
        json={
            "strategies": [
                "semantic_search",
                "trending",
            ],
            "query": "wireless headphones",
            "limit": 5,
            "candidate_limit": 20,
        },
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 1
    assert data["total_excluded"] == 0

    item = data["items"][0]

    assert item["product"]["id"] == str(product.id)
    assert item["strategy"] == "semantic_search"
    assert item["rank"] == 1
    assert len(item["contributions"]) == 2

    assert {
        contribution["strategy"]
        for contribution in item["contributions"]
    } == {
        "semantic_search",
        "trending",
    }

    assert len(recommendation_service.calls) == 2
    assert len(recommendation_service.orchestration_calls) == 1

    context = recommendation_service.orchestration_calls[0][
        "context"
    ]

    assert context.tenant_id == tenant_a.id
    assert context.strategy == "orchestrated"


def test_orchestration_uses_authenticated_tenant(
    client,
    db_session,
    two_tenants_api_keys,
    recommendation_service,
):
    tenant_a, raw_key_a, tenant_b, _ = two_tenants_api_keys

    product_a = create_product(
        db_session,
        tenant_a.id,
        "Tenant A Product",
    )

    product_b = create_product(
        db_session,
        tenant_b.id,
        "Tenant B Product",
    )

    recommendation_service.candidates[
        CandidateStrategy.TRENDING
    ] = [
        make_candidate(
            product_a,
            CandidateStrategy.TRENDING,
        )
    ]

    response = client.post(
        "/api/v1/recommendations/orchestrate",
        json={
            "strategies": ["trending"],
        },
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 200

    assert recommendation_service.calls[0]["tenant_id"] == tenant_a.id
    assert (
        recommendation_service.orchestration_calls[0]["context"].tenant_id
        == tenant_a.id
    )

    assert response.json()["items"][0]["product"]["id"] == str(
        product_a.id
    )

    assert product_b.id != product_a.id


def test_orchestration_rejects_product_from_another_tenant(
    client,
    db_session,
    two_tenants_api_keys,
    recommendation_service,
):
    _, raw_key_a, tenant_b, _ = two_tenants_api_keys

    product_b = create_product(
        db_session,
        tenant_b.id,
        "Tenant B Product",
    )

    response = client.post(
        "/api/v1/recommendations/orchestrate",
        json={
            "strategies": ["similar_products"],
            "product_id": str(product_b.id),
        },
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Product not found."
    assert recommendation_service.calls == []
    assert recommendation_service.orchestration_calls == []


def test_orchestration_rejects_customer_from_another_tenant(
    client,
    db_session,
    two_tenants_api_keys,
    recommendation_service,
):
    _, raw_key_a, tenant_b, _ = two_tenants_api_keys

    customer_b = create_customer(
        db_session,
        tenant_b.id,
    )

    response = client.post(
        "/api/v1/recommendations/orchestrate",
        json={
            "strategies": ["personalized"],
            "customer_id": str(customer_b.id),
        },
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Customer not found."
    assert recommendation_service.calls == []


@pytest.mark.parametrize(
    "payload",
    [
        {"strategies": []},
        {"strategies": ["semantic_search"]},
        {"strategies": ["similar_products"]},
        {"strategies": ["personalized"]},
        {
            "strategies": [
                "semantic_search",
                "semantic_search",
            ],
            "query": "headphones",
        },
        {
            "strategies": ["trending"],
            "limit": 0,
        },
        {
            "strategies": ["trending"],
            "limit": 11,
        },
        {
            "strategies": ["trending"],
            "candidate_limit": 101,
        },
        {
            "strategies": ["trending"],
            "min_support": 0,
        },
        {
            "strategies": ["unknown_strategy"],
        },
    ],
)
def test_orchestration_rejects_invalid_requests(
    client,
    two_tenants_api_keys,
    recommendation_service,
    payload,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    response = client.post(
        "/api/v1/recommendations/orchestrate",
        json=payload,
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 422
    assert recommendation_service.calls == []
    assert recommendation_service.orchestration_calls == []


def test_orchestration_requires_api_key(client):
    response = client.post(
        "/api/v1/recommendations/orchestrate",
        json={
            "strategies": ["trending"],
        },
    )

    assert response.status_code == 401


def test_orchestration_returns_503_when_index_is_unavailable(
    client,
    two_tenants_api_keys,
    recommendation_service,
):
    _, raw_key_a, _, _ = two_tenants_api_keys

    recommendation_service.raise_index_error = True

    response = client.post(
        "/api/v1/recommendations/orchestrate",
        json={
            "strategies": ["semantic_search"],
            "query": "headphones",
        },
        headers={"X-API-Key": raw_key_a},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "The recommendation index is not available yet."
    )

    assert recommendation_service.orchestration_calls == []
