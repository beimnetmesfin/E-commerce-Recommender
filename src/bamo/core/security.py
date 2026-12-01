
import hashlib
import secrets


API_KEY_PREFIX = "bamo_live_"


def generate_api_key() -> str:
    """Generate a cryptographically secure API key."""
    random_token = secrets.token_urlsafe(32)

    return f"{API_KEY_PREFIX}{random_token}"


def hash_api_key(api_key: str) -> str:
    """Return the SHA-256 hash of an API key."""
    return hashlib.sha256(
        api_key.encode("utf-8")
    ).hexdigest()


def get_api_key_prefix(api_key: str) -> str:
    """Return a short, non-secret identifier for key lookup."""
    return api_key[:16]
