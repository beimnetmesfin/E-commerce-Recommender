
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from bamo.ml.workers import runner


def configure_runner_dependencies(monkeypatch):
    session_factory = MagicMock()
    session = MagicMock()

    session_factory.return_value.__enter__.return_value = session

    embedding_service = MagicMock()
    embedding_service.dimension = 384

    index_manager = MagicMock()

    worker = MagicMock()

    monkeypatch.setattr(
        runner,
        "get_settings",
        lambda: SimpleNamespace(
            index_generation_cleanup_interval_seconds=86400
        ),
    )

    monkeypatch.setattr(
        runner,
        "get_session_factory",
        lambda: session_factory,
    )

    monkeypatch.setattr(
        runner,
        "EmbeddingService",
        lambda: embedding_service,
    )

    monkeypatch.setattr(
        runner,
        "IndexManager",
        lambda **kwargs: index_manager,
    )

    monkeypatch.setattr(
        runner,
        "IndexSyncWorker",
        lambda **kwargs: worker,
    )

    monkeypatch.setattr(
        runner,
        "cleanup_all_tenant_generations",
        lambda **kwargs: True,
    )

    dispose_engine = MagicMock()

    monkeypatch.setattr(
        runner,
        "dispose_database_engine",
        dispose_engine,
    )

    return session_factory, worker, dispose_engine


def test_shutdown_during_cleanup_prevents_new_job_claim(
    monkeypatch,
):
    shutdown_event = Event()

    session_factory, worker, dispose_engine = (
        configure_runner_dependencies(monkeypatch)
    )

    def cleanup(**kwargs):
        shutdown_event.set()
        return True

    monkeypatch.setattr(
        runner,
        "cleanup_all_tenant_generations",
        cleanup,
    )

    runner.run_worker(shutdown_event)

    worker.process_next_job.assert_not_called()
    session_factory.assert_not_called()
    dispose_engine.assert_called_once_with()


def test_shutdown_during_active_job_waits_for_job_to_finish(
    monkeypatch,
):
    shutdown_event = Event()

    _, worker, dispose_engine = configure_runner_dependencies(
        monkeypatch
    )

    completed = []

    def process_job(db):
        completed.append("job_started")
        shutdown_event.set()
        completed.append("job_completed")
        return True

    worker.process_next_job.side_effect = process_job

    runner.run_worker(shutdown_event)

    assert completed == [
        "job_started",
        "job_completed",
    ]

    worker.process_next_job.assert_called_once()
    dispose_engine.assert_called_once_with()


def test_shutdown_signal_sets_event():
    shutdown_event = Event()

    runner._handle_shutdown_signal(
        signum=runner.signal.SIGTERM,
        frame=None,
        shutdown_event=shutdown_event,
    )

    assert shutdown_event.is_set()


def test_idle_worker_wait_is_interruptible(monkeypatch):
    shutdown_event = Event()

    _, worker, dispose_engine = configure_runner_dependencies(
        monkeypatch
    )

    worker.process_next_job.return_value = False

    def interruptible_wait(seconds):
        assert seconds == runner.POLL_INTERVAL_SECONDS
        shutdown_event.set()
        return True

    monkeypatch.setattr(
        shutdown_event,
        "wait",
        interruptible_wait,
    )

    runner.run_worker(shutdown_event)

    worker.process_next_job.assert_called_once()
    dispose_engine.assert_called_once_with()


def test_worker_disposes_engine_when_initialization_fails(
    monkeypatch,
):
    dispose_engine = MagicMock()

    monkeypatch.setattr(
        runner,
        "dispose_database_engine",
        dispose_engine,
    )

    monkeypatch.setattr(
        runner,
        "get_settings",
        MagicMock(side_effect=RuntimeError("Initialization failed.")),
    )

    with pytest.raises(
        RuntimeError,
        match="Initialization failed",
    ):
        runner.run_worker(Event())

    dispose_engine.assert_called_once_with()


def test_worker_disposes_engine_when_disposal_raises(
    monkeypatch,
):
    dispose_engine = MagicMock(
        side_effect=RuntimeError("Disposal failed.")
    )

    monkeypatch.setattr(
        runner,
        "dispose_database_engine",
        dispose_engine,
    )

    monkeypatch.setattr(
        runner,
        "get_settings",
        lambda: SimpleNamespace(
            index_generation_cleanup_interval_seconds=86400
        ),
    )

    monkeypatch.setattr(
        runner,
        "get_session_factory",
        MagicMock(side_effect=RuntimeError("Session setup failed.")),
    )

    with pytest.raises(
        RuntimeError,
        match="Disposal failed",
    ):
        runner.run_worker(Event())

    dispose_engine.assert_called_once_with()
