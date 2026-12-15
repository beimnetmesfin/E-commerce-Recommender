from bamo.recommendation.business_rules.policies import (
    RecommendationPolicy,
)


# Immutable default policy shared safely across recommendation requests.
DEFAULT_RECOMMENDATION_POLICY = RecommendationPolicy()


def get_default_recommendation_policy() -> RecommendationPolicy:
    """
    Return the default recommendation policy.

    Tenants can later receive their own validated policy without
    changing the global defaults.
    """

    return DEFAULT_RECOMMENDATION_POLICY