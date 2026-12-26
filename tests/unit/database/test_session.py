
from unittest.mock import MagicMock

import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

import bamo.database.session as session_module


def reset_database_state(monkeypatch):
    monkeypatch.setattr(session_module, "_engine", None)
    monkeypatch.setattr(session_module, "_session_factory", None)


def test_session_factory_hides_sql_parameters(monkeypatch):
    sensitive_value = "BAMO-SENSITIVE-TEST-VALUE"

    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv(
        "DATABASE_URL",
        "sqlite+pysqlite:///:memory:",
    )

    reset_database_state(monkeypatch)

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
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv(
        "BAMO_SECURITY_APP_DATABASE_URL",
        "sqlite+pysqlite:///:memory:",
    )

    reset_database_state(monkeypatch)

    with pytest.raises(RuntimeError, match="Database URL"):
        session_module.get_session_factory()

    assert session_module._engine is None
    assert session_module._session_factory is None


def test_production_accepts_restricted_postgresql_database(
    monkeypatch,
    tmp_path,
):
    ca_file = tmp_path / "postgres-ca.crt"
    ca_file.write_text("test CA certificate", encoding="utf-8")

    monkeypatch.setenv("APP_ENV", "production")

    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql+psycopg://postgres:admin-secret@localhost:5432/bamo",
    )

    monkeypatch.setenv(
        "BAMO_SECURITY_APP_DATABASE_URL",
        (
            "postgresql+psycopg://bamo_app:app-secret@localhost:5432/bamo"
            f"?sslmode=verify-full&sslrootcert={ca_file.as_posix()}"
        ),
    )

    reset_database_state(monkeypatch)

    factory = session_module.get_session_factory()

    try:
        engine = factory.kw["bind"]

        assert engine.dialect.name == "postgresql"
        assert engine.url.username == "bamo_app"
        assert engine.url.query["sslmode"] == "verify-full"
        assert engine.url.query["sslrootcert"] == ca_file.as_posix()
        assert engine.hide_parameters is True

    finally:
        session_module.dispose_database_engine()


def test_production_rejects_missing_restricted_database_url(
    monkeypatch,
):
    monkeypatch.setenv("APP_ENV", "production")

    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql+psycopg://postgres:admin-secret@localhost:5432/bamo",
    )

    monkeypatch.delenv(
        "BAMO_SECURITY_APP_DATABASE_URL",
        raising=False,
    )

    reset_database_state(monkeypatch)

    with pytest.raises(
        RuntimeError,
        match="BAMO_SECURITY_APP_DATABASE_URL",
    ):
        session_module.get_session_factory()

    assert session_module._engine is None
    assert session_module._session_factory is None


def test_production_rejects_administrator_database_role(
    monkeypatch,
):
    monkeypatch.setenv("APP_ENV", "production")

    monkeypatch.setenv(
        "BAMO_SECURITY_APP_DATABASE_URL",
        "postgresql+psycopg://postgres:admin-secret@localhost:5432/bamo",
    )

    reset_database_state(monkeypatch)

    with pytest.raises(RuntimeError, match="Database URL"):
        session_module.get_session_factory()

    assert session_module._engine is None
    assert session_module._session_factory is None


def test_invalid_database_url_does_not_leak_credentials(monkeypatch):
    sensitive_value = "BAMO-DATABASE-SECRET"

    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv(
        "BAMO_SECURITY_APP_DATABASE_URL",
        f"postgresql://bamo_app:{sensitive_value}@localhost:invalid/bamo",
    )

    reset_database_state(monkeypatch)

    with pytest.raises(RuntimeError) as exc_info:
        session_module.get_session_factory()

    assert sensitive_value not in str(exc_info.value)
    assert session_module._engine is None
    assert session_module._session_factory is None


@pytest.mark.parametrize(
    "tls_query",
    [
        "",
        "?sslmode=disable&sslrootcert=/tmp/ca.crt",
        "?sslmode=allow&sslrootcert=/tmp/ca.crt",
        "?sslmode=prefer&sslrootcert=/tmp/ca.crt",
        "?sslmode=require&sslrootcert=/tmp/ca.crt",
        "?sslmode=verify-ca&sslrootcert=/tmp/ca.crt",
        "?sslmode=verify-full",
        "?sslmode=verify-full&sslrootcert=",
    ],
)
def test_production_rejects_unsafe_postgresql_tls_configuration(
    monkeypatch,
    tls_query,
):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv(
        "BAMO_SECURITY_APP_DATABASE_URL",
        (
            "postgresql+psycopg://bamo_app:app-secret@localhost:5432/bamo"
            f"{tls_query}"
        ),
    )

    reset_database_state(monkeypatch)

    with pytest.raises(RuntimeError, match="Database URL"):
        session_module.get_session_factory()

    assert session_module._engine is None
    assert session_module._session_factory is None


def test_production_rejects_nonexistent_postgresql_ca_file(
    monkeypatch,
    tmp_path,
):
    missing_ca = tmp_path / "missing-ca.crt"

    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv(
        "BAMO_SECURITY_APP_DATABASE_URL",
        (
            "postgresql+psycopg://bamo_app:app-secret@localhost:5432/bamo"
            f"?sslmode=verify-full&sslrootcert={missing_ca.as_posix()}"
        ),
    )

    reset_database_state(monkeypatch)

    with pytest.raises(RuntimeError, match="Database URL"):
        session_module.get_session_factory()

    assert session_module._engine is None
    assert session_module._session_factory is None


def test_production_rejects_duplicate_postgresql_tls_parameters(
    monkeypatch,
    tmp_path,
):
    ca_file = tmp_path / "postgres-ca.crt"
    ca_file.write_text("test CA certificate", encoding="utf-8")

    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv(
        "BAMO_SECURITY_APP_DATABASE_URL",
        (
            "postgresql+psycopg://bamo_app:app-secret@localhost:5432/bamo"
            f"?sslmode=require&sslmode=verify-full"
            f"&sslrootcert={ca_file.as_posix()}"
        ),
    )

    reset_database_state(monkeypatch)

    with pytest.raises(RuntimeError, match="Database URL"):
        session_module.get_session_factory()

    assert session_module._engine is None
    assert session_module._session_factory is None


def test_dispose_database_engine_disposes_initialized_engine(monkeypatch):
    engine = MagicMock()
    monkeypatch.setattr(session_module, "_engine", engine)

    session_module.dispose_database_engine()

    engine.dispose.assert_called_once_with()


def test_dispose_database_engine_handles_uninitialized_engine(
    monkeypatch,
):
    monkeypatch.setattr(session_module, "_engine", None)

    session_module.dispose_database_engine()


def test_get_db_closes_session_after_success(monkeypatch):
    session = MagicMock()
    factory = MagicMock(return_value=session)

    monkeypatch.setattr(
        session_module,
        "get_session_factory",
        lambda: factory,
    )

    generator = session_module.get_db()

    assert next(generator) is session

    with pytest.raises(StopIteration):
        next(generator)

    session.close.assert_called_once_with()


def test_get_db_closes_session_after_exception(monkeypatch):
    session = MagicMock()
    factory = MagicMock(return_value=session)

    monkeypatch.setattr(
        session_module,
        "get_session_factory",
        lambda: factory,
    )

    generator = session_module.get_db()

    assert next(generator) is session

    with pytest.raises(RuntimeError, match="Simulated request failure"):
        generator.throw(RuntimeError("Simulated request failure"))

    session.close.assert_called_once_with()
