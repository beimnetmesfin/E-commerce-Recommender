import statistics
import time
from types import SimpleNamespace
from uuid import uuid4

from bamo.recommendation.business_rules import (
    RecommendationContext,
    RecommendationPolicy,
    filter_candidates,
)

tenant_id = uuid4()
context = RecommendationContext(
    tenant_id=tenant_id,
    customer_id=uuid4(),
    strategy="personalized",
)

policy = RecommendationPolicy(
    include_categories=frozenset({"Electronics", "Fashion"}),
    exclude_categories=frozenset({"Restricted", "Clearance"}),
)

categories = [
    "Electronics",
    "Fashion",
    "Home",
    "Restricted",
    "Clearance",
    None,
]

candidates = [
    (
        SimpleNamespace(
            id=uuid4(),
            tenant_id=tenant_id,
            is_active=True,
            stock=10,
            price=100,
            currency="USD",
            category=categories[i % len(categories)],
        ),
        0.9,
    )
    for i in range(10_000)
]


def run_once():
    result = filter_candidates(candidates, context, policy)
    assert result.total_input == 10_000
    assert result.total_eligible + result.total_excluded == 10_000
    return result


for _ in range(2):
    run_once()

measurements = []
result = None

for _ in range(7):
    start = time.perf_counter()
    result = run_once()
    measurements.append((time.perf_counter() - start) * 1000)

print("Business rules filtering benchmark")
print("Candidates: 10,000")
print("Warmups: 2")
print("Measured runs: 7")
print(f"Median: {statistics.median(measurements):.3f} ms")
print(f"Minimum: {min(measurements):.3f} ms")
print(f"Maximum: {max(measurements):.3f} ms")
print(f"Eligible: {result.total_eligible}")
print(f"Excluded: {result.total_excluded}")
