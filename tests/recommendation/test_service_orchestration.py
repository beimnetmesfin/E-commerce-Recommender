
from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

from bamo.recommendation.business_rules.context import (
    RecommendationContext,
)
from bamo.recommendation.business_rules.policies import (
    RecommendationPolicy,
)
from bamo.recommendation.candidate_generation.candidate import (
    CandidateScoreType,
    CandidateStrategy,
    RecommendationCandidate,
)
from bamo.recommendation.orchestration import (
    RecommendationOrchestrator,
)
from bamo.recommendation.service import RecommendationService


class FakeOrchestrator:
    def __init__(self):
        self.received_candidates = None
        self.received_context = None
        self.received_policy = None
        self.result = object()

    def orchestrate(self, *, candidates, context, policy=None):
        self.received_candidates = candidates
        self.received_context = context
        self.received_policy = policy
        return self.result


def make_service(orchestrator=None):
    return RecommendationService(
        embedding_service=SimpleNamespace(dimension=3),
        index_manager=SimpleNamespace(dimension=3),
        orchestrator=orchestrator,
    )


def make_candidate(tenant_id):
    product = SimpleNamespace(
        id=uuid4(),
        tenant_id=tenant_id,
        is_active=True,
        stock=10,
        category="Electronics",
        price=Decimal("100.00"),
        currency="ETB",
        created_at=datetime.now(timezone.utc),
    )

    return RecommendationCandidate(
        product=product,
        strategy=CandidateStrategy.SEMANTIC_SEARCH,
        raw_score=0.95,
        score_type=CandidateScoreType.SIMILARITY,
    )


def test_service_delegates_candidates_context_and_policy():
    fake_orchestrator = FakeOrchestrator()
    service = make_service(orchestrator=fake_orchestrator)

    tenant_id = uuid4()
    candidates = [make_candidate(tenant_id)]
    context = RecommendationContext(tenant_id=tenant_id)
    policy = RecommendationPolicy(exclude_out_of_stock=True)

    result = service.orchestrate_candidates(
        candidates=candidates,
        context=context,
        policy=policy,
    )

    assert result is fake_orchestrator.result
    assert fake_orchestrator.received_candidates is candidates
    assert fake_orchestrator.received_context is context
    assert fake_orchestrator.received_policy is policy


def test_service_uses_default_recommendation_orchestrator():
    service = make_service()

    tenant_id = uuid4()
    candidate = make_candidate(tenant_id)
    context = RecommendationContext(tenant_id=tenant_id)

    assert isinstance(service.orchestrator, RecommendationOrchestrator)

    result = service.orchestrate_candidates(
        candidates=[candidate],
        context=context,
    )

    assert result.total_recommended == 1
    assert result.total_excluded == 0
    assert result.recommendations[0].candidate is candidate
    assert result.recommendations[0].rank == 1


def test_service_orchestration_preserves_tenant_isolation():
    service = make_service()

    tenant_id = uuid4()
    valid_candidate = make_candidate(tenant_id)
    other_tenant_candidate = make_candidate(uuid4())

    result = service.orchestrate_candidates(
        candidates=[
            valid_candidate,
            other_tenant_candidate,
        ],
        context=RecommendationContext(tenant_id=tenant_id),
    )

    assert result.total_recommended == 1
    assert result.total_excluded == 1

    assert result.recommendations[0].candidate is valid_candidate

    excluded = result.business_rules_result.excluded_candidates[0]

    assert excluded.candidate is other_tenant_candidate
    assert excluded.reasons == ("tenant_mismatch",)
