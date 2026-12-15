
from types import SimpleNamespace
from uuid import uuid4

import pytest

from bamo.recommendation.candidate_generation import (
    CandidateGenerationService,
    CandidateScoreType,
    CandidateStrategy,
    RecommendationCandidate,
)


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


@pytest.fixture
def products():
    return (
        SimpleNamespace(id=uuid4()),
        SimpleNamespace(id=uuid4()),
    )


@pytest.fixture
def service(products):
    first, second = products

    return CandidateGenerationService(
        semantic_source=FakeSemanticSource([(first, 0.95)]),
        similar_product_source=FakeSimilarSource([(first, 0.90)]),
        trending_source=FakeTrendingSource([(first, 15)]),
        personalized_source=FakePersonalizedSource([(first, 0.88)]),
        frequently_bought_together_source=FakeFBBTSource(
            [(first, 4)]
        ),
        cold_start_source=FakeColdStartSource(
            [(first, 12), (second, None)]
        ),
    )


def test_semantic_candidates_include_strategy_metadata(
    service,
    products,
):
    candidates = service.generate_candidates_with_metadata(
        db=None,
        tenant_id=uuid4(),
        query="headphones",
    )

    assert len(candidates) == 1
    candidate = candidates[0]

    assert isinstance(candidate, RecommendationCandidate)
    assert candidate.product is products[0]
    assert candidate.strategy == CandidateStrategy.SEMANTIC_SEARCH
    assert candidate.raw_score == 0.95
    assert candidate.score_type == CandidateScoreType.SIMILARITY
    assert candidate.metadata == {}


def test_similar_product_candidates_include_strategy_metadata(
    service,
    products,
):
    candidates = service.generate_similar_products_with_metadata(
        db=None,
        tenant_id=uuid4(),
        product_id=uuid4(),
    )

    candidate = candidates[0]

    assert candidate.product is products[0]
    assert candidate.strategy == CandidateStrategy.SIMILAR_PRODUCTS
    assert candidate.raw_score == 0.90
    assert candidate.score_type == CandidateScoreType.SIMILARITY


def test_trending_candidates_preserve_weighted_popularity_score(
    service,
    products,
):
    candidates = service.generate_trending_products_with_metadata(
        db=None,
        tenant_id=uuid4(),
    )

    candidate = candidates[0]

    assert candidate.product is products[0]
    assert candidate.strategy == CandidateStrategy.TRENDING
    assert candidate.raw_score == 15
    assert isinstance(candidate.raw_score, int)
    assert (
        candidate.score_type
        == CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE
    )


def test_personalized_candidates_include_strategy_metadata(
    service,
    products,
):
    candidates = service.generate_personalized_products_with_metadata(
        db=None,
        tenant_id=uuid4(),
        customer_id=uuid4(),
    )

    candidate = candidates[0]

    assert candidate.product is products[0]
    assert candidate.strategy == CandidateStrategy.PERSONALIZED
    assert candidate.raw_score == 0.88
    assert candidate.score_type == CandidateScoreType.SIMILARITY


def test_frequently_bought_together_preserves_order_support(
    service,
    products,
):
    candidates = (
        service.generate_frequently_bought_together_with_metadata(
            db=None,
            tenant_id=uuid4(),
            product_id=uuid4(),
            min_support=2,
        )
    )

    candidate = candidates[0]

    assert candidate.product is products[0]
    assert (
        candidate.strategy
        == CandidateStrategy.FREQUENTLY_BOUGHT_TOGETHER
    )
    assert candidate.raw_score == 4
    assert isinstance(candidate.raw_score, int)
    assert (
        candidate.score_type
        == CandidateScoreType.DISTINCT_ELIGIBLE_ORDER_SUPPORT
    )


def test_cold_start_identifies_trending_origin(
    service,
    products,
):
    candidates = service.generate_cold_start_products_with_metadata(
        db=None,
        tenant_id=uuid4(),
    )

    candidate = candidates[0]

    assert candidate.product is products[0]
    assert candidate.strategy == CandidateStrategy.COLD_START
    assert candidate.raw_score == 12
    assert (
        candidate.score_type
        == CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE
    )
    assert candidate.metadata["origin"] == "trending"


def test_cold_start_identifies_catalog_fallback_origin(
    service,
    products,
):
    candidates = service.generate_cold_start_products_with_metadata(
        db=None,
        tenant_id=uuid4(),
    )

    candidate = candidates[1]

    assert candidate.product is products[1]
    assert candidate.strategy == CandidateStrategy.COLD_START
    assert candidate.raw_score is None
    assert candidate.score_type == CandidateScoreType.UNSCORED
    assert candidate.metadata["origin"] == "catalog_fallback"


def test_candidate_metadata_is_immutable(products):
    candidate = RecommendationCandidate(
        product=products[0],
        strategy=CandidateStrategy.TRENDING,
        raw_score=10,
        score_type=CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE,
        metadata={"window_days": 7},
    )

    with pytest.raises(TypeError):
        candidate.metadata["window_days"] = 30


def test_candidate_rejects_invalid_score():
    with pytest.raises(
        ValueError,
        match="Candidate raw score must be numeric or None",
    ):
        RecommendationCandidate(
            product=SimpleNamespace(id=uuid4()),
            strategy=CandidateStrategy.TRENDING,
            raw_score="high",
            score_type=CandidateScoreType.WEIGHTED_RECENT_INTERACTION_SCORE,
        )
