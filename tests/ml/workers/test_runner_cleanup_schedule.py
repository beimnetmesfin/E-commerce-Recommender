
from unittest.mock import Mock

from bamo.ml.workers import runner


def test_successful_cleanup_uses_configured_interval(monkeypatch):
    cleanup = Mock(return_value=True)

    monkeypatch.setattr(
        runner,
        "cleanup_all_tenant_generations",
        cleanup,
    )

    result = runner.run_cleanup_cycle(
        session_factory=Mock(),
        index_manager=Mock(),
        cleanup_interval_seconds=86400,
    )

    assert result == 86400
    cleanup.assert_called_once()


def test_failed_cleanup_uses_five_minute_retry(monkeypatch):
    cleanup = Mock(return_value=False)

    monkeypatch.setattr(
        runner,
        "cleanup_all_tenant_generations",
        cleanup,
    )

    result = runner.run_cleanup_cycle(
        session_factory=Mock(),
        index_manager=Mock(),
        cleanup_interval_seconds=86400,
    )

    assert result == 300
    cleanup.assert_called_once()


def test_unexpected_cleanup_exception_uses_retry_interval(monkeypatch):
    cleanup = Mock(
        side_effect=RuntimeError("Unexpected cleanup error")
    )

    monkeypatch.setattr(
        runner,
        "cleanup_all_tenant_generations",
        cleanup,
    )

    result = runner.run_cleanup_cycle(
        session_factory=Mock(),
        index_manager=Mock(),
        cleanup_interval_seconds=86400,
    )

    assert result == 300
    cleanup.assert_called_once()
