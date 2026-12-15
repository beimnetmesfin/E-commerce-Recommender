
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

from bamo.recommendation.business_rules.context import (
    RecommendationContext,
)
from bamo.recommendation.candidate_generation import (
    CandidateGenerationService,
    CandidateScoreType,
    CandidateStrategy,
)
from bamo.recommendation.service import RecommendationService


class FakeSemanticSource:
    def __init__(self, results):
        self.results = results

    def retrieve_candidates(self, **kwargs):
        return self.results


class FakeSimilarSource:
    def __init__(self, results):
        self.results = results

    def retrieve_similar_products(self, **kwargs):
        return self.results


class FakeTrendingSource:
    def __init__(self, results):
        self.results = results

    def retrieve_trending_products(self, **kwargs):
        return self.results


class FakePersonalizedSource:
    def __init__(self, results):
        self.results = results

    def retrieve_personalized_products(self, **kwargs):
        return self.results


class FakeFBBTSource:
    def __init__(self, results):
        self.results = results

    def retrieve_frequently_bought_together(self, **kwargs):
        return self.results


class FakeColdStartSource:
    def __init__(self, results):
        self.results = results

    def retrieve_cold_start_products(self, **kwargs):
        return self.results


def make_product(tenant_id, category):
    return SimpleNamespace(
        id=uuid4(),
        tenant_id=tenant_id,
        is_active=True,
        stock=10,
        category=category,
        price=Decimal("100.00"),
        currency="ETB",
        created_at=__import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ),
    )


def test_all_six_strategies_flow_through_public_service():
    tenant_id = uuid4()

    shared_product = make_product(tenant_id, "Electronics")
    similar_product = make_product(tenant_id, "Fashion")
    personalized_product = make_product(tenant_id, "Books")
    fbbt_product = make_product(tenant_id, "Home")
    cold_start_product = make_product(tenant_id, "Sports")

    candidate_generation = CandidateGenerationService(
        semantic_source=FakeSemanticSource([
            (shared_product, 0.95),
        ]),
        similar_product_source=FakeSimilarSource([
            (similar_product, 0.90),
        ]),
        trending_source=FakeTrendingSource([
            (shared_product, 15),
        ]),
        personalized_source=FakePersonalizedSource([
            (personalized_product, 0.88),
        ]),
        frequently_bought_together_source=FakeFBBTSource([
            (fbbt_product, 4),
        ]),
        cold_start_source=FakeColdStartSource([
            (cold_start_product, None),
        ]),
    )

    service = RecommendationService(
        embedding_service=SimpleNamespace(dimension=3),
        index_manager=SimpleNamespace(dimension=3),
    )

    service.candidate_generation_service = candidate_generation

    # Retrieve candidates through the public service methods.
    candidates = []

    candidates.extend(
        service.retrieve_candidates_with_metadata(
            db=None,
            tenant_id=tenant_id,
            query="test query",
        )
    )

    candidates.extend(
        service.retrieve_similar_products_with_metadata(
            db=None,
            tenant_id=tenant_id,
            product_id=uuid4(),
        )
    )

    candidates.extend(
        service.retrieve_trending_products_with_metadata(
            db=None,
            tenant_id=tenant_id,
        )
    )

    candidates.extend(
        service.retrieve_personalized_products_with_metadata(
            db=None,
            tenant_id=tenant_id,
            customer_id=uuid4(),
        )
    )

    candidates.extend(
        service.retrieve_frequently_bought_together_with_metadata(
            db=None,
            tenant_id=tenant_id,
            product_id=uuid4(),
        )
    )

    candidates.extend(
        service.retrieve_cold_start_products_with_metadata(
            db=None,
            tenant_id=tenant_id,
        )
    )

    # Verify all six strategies reached the public service.
    assert {
        candidate.strategy for candidate in candidates
    } == {
        CandidateStrategy.SEMANTIC_SEARCH,
        CandidateStrategy.SIMILAR_PRODUCTS,
        CandidateStrategy.PERSONALIZED,
        CandidateStrategy.TRENDING,
        CandidateStrategy.FREQUENTLY_BOUGHT_TOGETHER,
        CandidateStrategy.COLD_START,
    }

    # Verify the score types were preserved.
    score_types = {
        candidate.strategy: candidate.score_type
        for candidate in candidates
    }

    assert score_types[CandidateStrategy.SEMANTIC_SEARCH] == (
        CandidateScoreType.SIMILARITY
    )
    assert score_types[CandidateStrategy.SIMILAR_PRODUCTS] == (
        CandidateScoreType.SIMILARITY
    )
    assert score_types[CandidateStrategy.PERSONALIZED] == (
        CandidateScoreType.SIMILARITY
    )
    assert score_types[CandidateStrategy.TRENDING] == (
        CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE
    )
    assert score_types[
        CandidateStrategy.FREQUENTLY_BOUGHT_TOGETHER
    ] == CandidateScoreType.DISTINCT_ELIGIBLE_ORDER_SUPPORT
    assert score_types[CandidateStrategy.COLD_START] == (
        CandidateScoreType.UNSCORED
    )

    # Pass the actual generated candidates into orchestration.
    result = service.orchestrate_candidates(
        candidates=candidates,
        context=RecommendationContext(tenant_id=tenant_id),
    )

    assert result.total_excluded == 0
    assert result.total_recommended == 5

    assert set(result.ranked_by_strategy) == set(CandidateStrategy)

    # The shared product must retain both strategy contributions.
    shared_recommendation = next(
        recommendation
        for recommendation in result.recommendations
        if recommendation.candidate.product.id == shared_product.id
    )

    assert len(shared_recommendation.contributions) == 2
