from unittest.mock import MagicMock

import pytest
from sqlalchemy.exc import OperationalError

import bamo.database.session as session_module


def reset_database_state(monkeypatch):
    monkeypatch.setattr(session_module, "_engine", None)
    monkeypatch.setattr(session_module, "_session_factory", None)


def test_database_connectivity_check_succeeds_with_available_database(
    monkeypatch,
):
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv(
        "DATABASE_URL",
        "sqlite+pysqlite:///:memory:",
    )

    reset_database_state(monkeypatch)

    session_module.verify_database_connection()

    assert session_module._engine is not None

    session_module.dispose_database_engine()


def test_database_connectivity_check_hides_connection_error(
    monkeypatch,
):
    reset_database_state(monkeypatch)

    engine = MagicMock()
    engine.connect.side_effect = OperationalError(
        "SELECT 1",
        {},
        Exception("BAMO-CONNECTION-SECRET"),
    )

    monkeypatch.setattr(session_module, "_engine", engine)
    monkeypatch.setattr(
        session_module,
        "_session_factory",
        MagicMock(),
    )

    with pytest.raises(
        RuntimeError,
        match="Database connectivity check failed.",
    ) as exc_info:
        session_module.verify_database_connection()

    assert "BAMO-CONNECTION-SECRET" not in str(exc_info.value)
    engine.connect.assert_called_once_with()


def test_database_connectivity_check_rejects_unexpected_result(
    monkeypatch,
):
    reset_database_state(monkeypatch)

    connection = MagicMock()
    connection.execute.return_value.scalar_one.return_value = 0

    engine = MagicMock()
    engine.connect.return_value.__enter__.return_value = connection

    monkeypatch.setattr(session_module, "_engine", engine)
    monkeypatch.setattr(
        session_module,
        "_session_factory",
        MagicMock(),
    )

    with pytest.raises(
        RuntimeError,
        match="Database connectivity check failed.",
    ):
        session_module.verify_database_connection()
