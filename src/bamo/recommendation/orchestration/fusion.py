from collections import defaultdict
from math import isfinite
from typing import Mapping, Sequence

from bamo.recommendation.candidate_generation.candidate import (
    CandidateStrategy,
)
from bamo.recommendation.orchestration.schemas import (
    FusedCandidate,
    StrategyContribution,
)
from bamo.recommendation.ranking.schemas import RankedCandidate


def fuse_ranked_candidates(
    ranked_by_strategy: Mapping[
        CandidateStrategy,
        Sequence[RankedCandidate],
    ],
    strategy_weights: Mapping[CandidateStrategy, float],
    rrf_k: int = 60,
) -> tuple[FusedCandidate, ...]:
    """
    Combine strategy rankings using Weighted Reciprocal Rank Fusion.

    Raw candidate scores are never compared across strategies.
    Duplicate products within one strategy contribute only their best rank.
    Every original strategy candidate and its metadata are preserved.
    """

    if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k < 1:
        raise ValueError("rrf_k must be a positive integer.")

    for strategy, weight in strategy_weights.items():
        if not isinstance(strategy, CandidateStrategy):
            raise ValueError("Invalid strategy weight key.")

        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not isfinite(weight)
            or weight < 0
        ):
            raise ValueError(
                "Strategy weights must be finite and non-negative."
            )

    product_groups = defaultdict(dict)

    for strategy, ranked_candidates in ranked_by_strategy.items():
        if not isinstance(strategy, CandidateStrategy):
            raise ValueError("Invalid strategy in ranking results.")

        weight = strategy_weights.get(strategy, 1.0)

        if weight == 0:
            continue

        for ranked in ranked_candidates:
            if ranked.candidate.strategy != strategy:
                raise ValueError(
                    "Ranked candidate strategy does not match its group."
                )

            product_id = ranked.candidate.product.id
            existing = product_groups[product_id].get(strategy)

            if existing is None or ranked.rank < existing.rank:
                product_groups[product_id][strategy] = ranked

    fused_candidates = []

    for strategy_candidates in product_groups.values():
        contributions = []

        for strategy, ranked in strategy_candidates.items():
            weight = strategy_weights.get(strategy, 1.0)
            contribution_score = weight / (rrf_k + ranked.rank)

            contributions.append(
                StrategyContribution(
                    candidate=ranked.candidate,
                    strategy=strategy,
                    strategy_rank=ranked.rank,
                    ranking_score=ranked.ranking_score,
                    fusion_score=contribution_score,
                )
            )

        contributions.sort(
            key=lambda item: (
                -item.fusion_score,
                item.strategy.value,
            )
        )

        total_score = sum(
            contribution.fusion_score
            for contribution in contributions
        )

        strongest = contributions[0]
        selected_candidate = strongest.candidate

        fused_candidates.append(
            FusedCandidate(
                candidate=selected_candidate,
                fusion_score=total_score,
                contributions=tuple(contributions),
                best_rank=min(
                    contribution.strategy_rank
                    for contribution in contributions
                ),
            )
        )

    fused_candidates.sort(
        key=lambda item: (
            -item.fusion_score,
            item.best_rank,
            str(item.candidate.product.id),
        )
    )

    return tuple(fused_candidates)