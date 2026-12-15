
from uuid import uuid4

import pytest

from bamo.ml.workers import index_generation_cleanup_runner as cleanup_runner


class FakeScalarResult:
    def __init__(self, values):
        self.values = values

    def all(self):
        return self.values


class FakeSession:
    def __init__(self, tenant_ids=None, discovery_error=None):
        self.tenant_ids = tenant_ids or []
        self.discovery_error = discovery_error
        self.committed = False
        self.rolled_back = False
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def scalars(self, statement):
        if self.discovery_error:
            raise self.discovery_error

        return FakeScalarResult(self.tenant_ids)

    def commit(self):
        self.committed = True

    def rollback(self):
        self.rolled_back = True

    def close(self):
        self.closed = True


def make_session_factory(discovery_session, tenant_sessions):
    discovery_used = False

    def session_factory():
        nonlocal discovery_used

        if not discovery_used:
            discovery_used = True
            return discovery_session

        session = FakeSession()
        tenant_sessions.append(session)
        return session

    return session_factory


def test_cleanup_processes_all_tenants_and_commits_each_transaction(
    monkeypatch,
):
    tenant_ids = [uuid4(), uuid4(), uuid4()]

    discovery_session = FakeSession(tenant_ids=tenant_ids)
    tenant_sessions = []

    session_factory = make_session_factory(
        discovery_session,
        tenant_sessions,
    )

    deleted_generations = {
        tenant_ids[0]: [object(), object()],
        tenant_ids[1]: [],
        tenant_ids[2]: [object()],
    }

    def fake_cleanup(db, index_manager, tenant_id):
        return deleted_generations[tenant_id]

    monkeypatch.setattr(
        cleanup_runner,
        "cleanup_tenant_generations",
        fake_cleanup,
    )

    result = cleanup_runner.cleanup_all_tenant_generations(
        session_factory=session_factory,
        index_manager=object(),
    )

    assert result is True
    assert discovery_session.closed is True
    assert len(tenant_sessions) == 3

    for session in tenant_sessions:
        assert session.committed is True
        assert session.rolled_back is False
        assert session.closed is True


def test_cleanup_continues_after_one_tenant_fails(monkeypatch):
    tenant_ids = [uuid4(), uuid4(), uuid4()]

    discovery_session = FakeSession(tenant_ids=tenant_ids)
    tenant_sessions = []

    session_factory = make_session_factory(
        discovery_session,
        tenant_sessions,
    )

    def fake_cleanup(db, index_manager, tenant_id):
        if tenant_id == tenant_ids[1]:
            raise RuntimeError("Simulated cleanup failure")

        return []

    monkeypatch.setattr(
        cleanup_runner,
        "cleanup_tenant_generations",
        fake_cleanup,
    )

    result = cleanup_runner.cleanup_all_tenant_generations(
        session_factory=session_factory,
        index_manager=object(),
    )

    assert result is False
    assert len(tenant_sessions) == 3

    assert tenant_sessions[0].committed is True
    assert tenant_sessions[0].rolled_back is False

    assert tenant_sessions[1].committed is False
    assert tenant_sessions[1].rolled_back is True

    assert tenant_sessions[2].committed is True
    assert tenant_sessions[2].rolled_back is False

    assert all(session.closed for session in tenant_sessions)


def test_cleanup_returns_success_when_no_tenants_exist(monkeypatch):
    discovery_session = FakeSession(tenant_ids=[])

    monkeypatch.setattr(
        cleanup_runner,
        "cleanup_tenant_generations",
        lambda **kwargs: pytest.fail(
            "Cleanup should not run when there are no tenants."
        ),
    )

    result = cleanup_runner.cleanup_all_tenant_generations(
        session_factory=lambda: discovery_session,
        index_manager=object(),
    )

    assert result is True
    assert discovery_session.closed is True


def test_cleanup_returns_failure_when_tenant_discovery_fails():
    discovery_session = FakeSession(
        discovery_error=RuntimeError("Database unavailable")
    )

    result = cleanup_runner.cleanup_all_tenant_generations(
        session_factory=lambda: discovery_session,
        index_manager=object(),
    )

    assert result is False
    assert discovery_session.closed is True
