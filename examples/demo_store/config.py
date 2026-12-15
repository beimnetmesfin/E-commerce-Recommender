
import os

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class DemoStoreSettings:
    """Configuration for the external demo storefront."""

    bamo_api_base_url: str
    bamo_tenant_api_key: str | None
    request_timeout: float


@lru_cache(maxsize=1)
def get_settings() -> DemoStoreSettings:
    """Load demo-store settings from environment variables."""

    base_url = os.getenv(
        "BAMO_API_BASE_URL",
        "http://127.0.0.1:8000",
    ).strip().rstrip("/")

    if not base_url.startswith(("http://", "https://")):
        raise ValueError(
            "BAMO_API_BASE_URL must use HTTP or HTTPS."
        )

    api_key = os.getenv("BAMO_TENANT_API_KEY")

    if api_key is not None:
        api_key = api_key.strip() or None

    timeout_value = os.getenv(
        "BAMO_REQUEST_TIMEOUT",
        "10",
    )

    try:
        timeout = float(timeout_value)
    except ValueError as exc:
        raise ValueError(
            "BAMO_REQUEST_TIMEOUT must be a number."
        ) from exc

    if timeout <= 0:
        raise ValueError(
            "BAMO_REQUEST_TIMEOUT must be positive."
        )

    return DemoStoreSettings(
        bamo_api_base_url=base_url,
        bamo_tenant_api_key=api_key,
        request_timeout=timeout,
    )
