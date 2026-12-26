from unittest.mock import Mock
from uuid import UUID

from bamo.ml.workers.tenant_lock import (
    acquire_tenant_lock,
    tenant_lock_keys,
)


def test_tenant_lock_keys_are_deterministic():
    tenant_id = UUID("12345678-1234-5678-1234-567812345678")

    first_keys = tenant_lock_keys(tenant_id)
    second_keys = tenant_lock_keys(tenant_id)

    assert first_keys == second_keys
    assert len(first_keys) == 2


def test_tenant_lock_keys_fit_signed_32_bit_integers():
    tenant_id = UUID("12345678-1234-5678-1234-567812345678")

    key1, key2 = tenant_lock_keys(tenant_id)

    for key in (key1, key2):
        assert isinstance(key, int)
        assert -(2**31) <= key < 2**31


def test_acquire_tenant_lock_skips_non_postgresql_database():
    db = Mock()
    db.get_bind.return_value.dialect.name = "sqlite"

    tenant_id = UUID("12345678-1234-5678-1234-567812345678")

    acquire_tenant_lock(db, tenant_id)

    db.execute.assert_not_called()
