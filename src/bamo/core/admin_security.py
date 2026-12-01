
import secrets

from bamo.config import get_settings


class AdminConfigurationError(Exception):
    """Raised when administrator authentication is not configured safely."""


def verify_admin_token(candidate_token: str) -> bool:
    """
    Verify an administrator token using constant-time comparison.

    The configured token must contain at least 32 characters.
    """

    configured_token = get_settings().admin_api_token

    if not configured_token:
        raise AdminConfigurationError(
            "Administrator authentication is not configured."
        )

    if len(configured_token) < 32:
        raise AdminConfigurationError(
            "Administrator token must contain at least 32 characters."
        )

    if not candidate_token:
        return False

    return secrets.compare_digest(
        configured_token,
        candidate_token,
    )
