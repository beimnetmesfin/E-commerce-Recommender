
from uuid import uuid4

import numpy as np
import pytest

from bamo.ml.user_profiles.builder import UserProfileVector
from bamo.recommendation.candidate_generation.sources.personalized import (
    PersonalizedCandidateSource,
)


class FakeProfileBuilder:
    def __init__(self, profile=None):
        self.profile = profile
        self.calls = []

    def build(self, db, tenant_id, customer_id):
        self.calls.append((db, tenant_id, customer_id))
        return self.profile


class FakeSemanticSource:
    def __init__(self, results=None):
        self.results = results or []
        self.calls = []

    def retrieve_by_embedding(
        self,
        db,
        tenant_id,
        query_embedding,
        limit=10,
        exclude_product_ids=None,
    ):
        self.calls.append(
            {
                "db": db,
                "tenant_id": tenant_id,
                "query_embedding": query_embedding,
                "limit": limit,
                "exclude_product_ids": exclude_product_ids,
            }
        )
        return self.results


@pytest.fixture
def profile():
    return UserProfileVector(
        embedding=np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
        interacted_product_ids=(uuid4(), uuid4()),
    )


@pytest.fixture
def source(profile):
    profile_builder = FakeProfileBuilder(profile)
    semantic_source = FakeSemanticSource()

    return PersonalizedCandidateSource(
        profile_builder=profile_builder,
        semantic_source=semantic_source,
    ), profile_builder, semantic_source


def test_retrieves_personalized_products_using_profile(
    source,
    profile,
):
    personalized_source, profile_builder, semantic_source = source

    tenant_id = uuid4()
    customer_id = uuid4()
    db = object()

    results = personalized_source.retrieve_personalized_products(
        db=db,
        tenant_id=tenant_id,
        customer_id=customer_id,
        limit=5,
    )

    assert results == []

    assert len(profile_builder.calls) == 1
    assert profile_builder.calls[0] == (
        db,
        tenant_id,
        customer_id,
    )

    assert len(semantic_source.calls) == 1

    call = semantic_source.calls[0]

    assert call["db"] is db
    assert call["tenant_id"] == tenant_id
    assert call["limit"] == 5
    assert call["query_embedding"] is profile.embedding
    assert call["exclude_product_ids"] == (
        profile.interacted_product_ids
    )


def test_returns_empty_when_profile_is_unavailable():
    profile_builder = FakeProfileBuilder(profile=None)
    semantic_source = FakeSemanticSource()

    source = PersonalizedCandidateSource(
        profile_builder=profile_builder,
        semantic_source=semantic_source,
    )

    results = source.retrieve_personalized_products(
        db=object(),
        tenant_id=uuid4(),
        customer_id=uuid4(),
    )

    assert results == []
    assert semantic_source.calls == []


def test_returns_semantic_retrieval_results(source):
    personalized_source, _, semantic_source = source

    expected_results = [
        (object(), 0.95),
        (object(), 0.87),
    ]

    semantic_source.results = expected_results

    results = personalized_source.retrieve_personalized_products(
        db=object(),
        tenant_id=uuid4(),
        customer_id=uuid4(),
    )

    assert results == expected_results


@pytest.mark.parametrize(
    "tenant_id",
    ["invalid-tenant", None, 123],
)
def test_rejects_invalid_tenant_id(source, tenant_id):
    personalized_source, _, semantic_source = source

    with pytest.raises(ValueError, match="Invalid tenant ID"):
        personalized_source.retrieve_personalized_products(
            db=object(),
            tenant_id=tenant_id,
            customer_id=uuid4(),
        )

    assert semantic_source.calls == []


@pytest.mark.parametrize(
    "customer_id",
    ["invalid-customer", None, 123],
)
def test_rejects_invalid_customer_id(source, customer_id):
    personalized_source, _, semantic_source = source

    with pytest.raises(ValueError, match="Invalid customer ID"):
        personalized_source.retrieve_personalized_products(
            db=object(),
            tenant_id=uuid4(),
            customer_id=customer_id,
        )

    assert semantic_source.calls == []


@pytest.mark.parametrize(
    "limit",
    [0, -1, 101, True, 1.5, "10"],
)
def test_rejects_invalid_limit(source, limit):
    personalized_source, _, semantic_source = source

    with pytest.raises(
        ValueError,
        match="Limit must be between 1 and 100",
    ):
        personalized_source.retrieve_personalized_products(
            db=object(),
            tenant_id=uuid4(),
            customer_id=uuid4(),
            limit=limit,
        )

    assert semantic_source.calls == []
