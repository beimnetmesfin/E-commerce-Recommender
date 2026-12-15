
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from bamo.authentication.schemas import APIKeyCreateRequest


def test_api_key_without_expiration_is_allowed():
    request = APIKeyCreateRequest(name="Permanent key")

    assert request.expires_at is None


def test_api_key_accepts_timezone_aware_future_expiration():
    expiration = datetime.now(timezone.utc) + timedelta(days=30)

    request = APIKeyCreateRequest(
        name="Future expiration key",
        expires_at=expiration,
    )

    assert request.expires_at == expiration


def test_api_key_rejects_timezone_naive_expiration():
    expiration = datetime.now() + timedelta(days=30)

    with pytest.raises(
        ValidationError,
        match="Expiration date must include a timezone",
    ):
        APIKeyCreateRequest(
            name="Naive expiration key",
            expires_at=expiration,
        )


def test_api_key_rejects_past_expiration():
    expiration = datetime.now(timezone.utc) - timedelta(days=1)

    with pytest.raises(
        ValidationError,
        match="Expiration date must be in the future",
    ):
        APIKeyCreateRequest(
            name="Expired key",
            expires_at=expiration,
        )
