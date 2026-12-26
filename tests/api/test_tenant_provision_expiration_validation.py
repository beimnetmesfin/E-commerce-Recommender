from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from bamo.tenants.schemas import TenantProvisionRequest


def test_tenant_provision_without_expiration_is_allowed():
    request = TenantProvisionRequest(
        name="Test Store",
        slug="test-store",
    )

    assert request.expires_at is None


def test_tenant_provision_accepts_timezone_aware_future_expiration():
    expiration = datetime.now(timezone.utc) + timedelta(days=30)

    request = TenantProvisionRequest(
        name="Test Store",
        slug="test-store",
        expires_at=expiration,
    )

    assert request.expires_at == expiration


def test_tenant_provision_rejects_timezone_naive_expiration():
    expiration = datetime.now() + timedelta(days=30)

    with pytest.raises(
        ValidationError,
        match="Expiration date must include a timezone",
    ):
        TenantProvisionRequest(
            name="Test Store",
            slug="test-store",
            expires_at=expiration,
        )


def test_tenant_provision_rejects_past_expiration():
    expiration = datetime.now(timezone.utc) - timedelta(days=1)

    with pytest.raises(
        ValidationError,
        match="Expiration date must be in the future",
    ):
        TenantProvisionRequest(
            name="Test Store",
            slug="test-store",
            expires_at=expiration,
        )
