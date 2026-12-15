
from unittest.mock import MagicMock

import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

import bamo.database.session as session_module


def test_session_factory_hides_sql_parameters(monkeypatch):
    sensitive_value = "BAMO-SENSITIVE-TEST-VALUE"

    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv(
        "DATABASE_URL",
        "sqlite+pysqlite:///:memory:",
    )
    monkeypatch.setattr(session_module, "_engine", None)
    monkeypatch.setattr(session_module, "_session_factory", None)

    factory = session_module.get_session_factory()
    engine = factory.kw["bind"]

    try:
        assert engine is session_module._engine
        assert engine.hide_parameters is True

        with engine.connect() as connection:
            with pytest.raises(OperationalError) as exc_info:
                connection.execute(
                    text(
                        "SELECT value FROM nonexistent_table "
                        "WHERE value = :secret"
                    ),
                    {"secret": sensitive_value},
                )

        error_message = str(exc_info.value)

        assert sensitive_value not in error_message
        assert "SQL parameters hidden" in error_message

    finally:
        engine.dispose()


def test_production_rejects_sqlite_database(monkeypatch):
    database_url = (
        "sqlite+pysqlite:///:memory:"
    )

    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("DATABASE_URL", database_url)
    monkeypatch.setattr(session_module, "_engine", None)
    monkeypatch.setattr(session_module, "_session_factory", None)

    with pytest.raises(RuntimeError, match="DATABASE_URL"):
        session_module.get_session_factory()

    assert session_module._engine is None
    assert session_module._session_factory is None


def test_production_accepts_postgresql_database(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql+psycopg://bamo_user:secret-value@localhost:5432/bamo",
    )
    monkeypatch.setattr(session_module, "_engine", None)
    monkeypatch.setattr(session_module, "_session_factory", None)

    factory = session_module.get_session_factory()

    try:
        assert factory.kw["bind"].dialect.name == "postgresql"
        assert factory.kw["bind"].hide_parameters is True

    finally:
        session_module.dispose_database_engine()


def test_invalid_database_url_does_not_leak_credentials(monkeypatch):
    sensitive_value = "BAMO-DATABASE-SECRET"

    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv(
        "DATABASE_URL",
        f"postgresql://user:{sensitive_value}@localhost:invalid/bamo",
    )
    monkeypatch.setattr(session_module, "_engine", None)
    monkeypatch.setattr(session_module, "_session_factory", None)

    with pytest.raises(RuntimeError) as exc_info:
        session_module.get_session_factory()

    assert sensitive_value not in str(exc_info.value)
    assert session_module._engine is None
    assert session_module._session_factory is None


def test_dispose_database_engine_disposes_initialized_engine(monkeypatch):
    engine = MagicMock()
    monkeypatch.setattr(session_module, "_engine", engine)

    session_module.dispose_database_engine()

    engine.dispose.assert_called_once_with()


def test_dispose_database_engine_handles_uninitialized_engine(monkeypatch):
    monkeypatch.setattr(session_module, "_engine", None)

    session_module.dispose_database_engine()
