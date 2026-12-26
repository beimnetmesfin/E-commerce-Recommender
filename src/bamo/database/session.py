
import os
from threading import Lock
from time import perf_counter
from collections.abc import Generator
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.orm import Session, sessionmaker


_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


def _get_database_url() -> str:
    app_env = os.getenv(
        "APP_ENV",
        "development",
    ).strip().lower()

    variable_name = (
        "BAMO_SECURITY_APP_DATABASE_URL"
        if app_env == "production"
        else "DATABASE_URL"
    )

    database_url = os.getenv(variable_name)

    if not database_url:
        raise RuntimeError(
            f"{variable_name} environment variable is not configured."
        )

    return database_url


def _validate_database_url(database_url: str) -> None:
    try:
        parsed_url = make_url(database_url)
        backend = parsed_url.get_backend_name()

        if backend not in {"sqlite", "postgresql"}:
            raise ValueError

        app_env = os.getenv(
            "APP_ENV",
            "development",
        ).strip().lower()

        if app_env == "production":
            if backend != "postgresql":
                raise ValueError

            if parsed_url.username != "bamo_app":
                raise ValueError

            sslmode = parsed_url.query.get("sslmode")
            sslrootcert = parsed_url.query.get("sslrootcert")

            if sslmode != "verify-full":
                raise ValueError

            if not isinstance(sslrootcert, str) or not sslrootcert.strip():
                raise ValueError

            if not Path(sslrootcert).is_file():
                raise ValueError

    except (ArgumentError, ValueError, TypeError, OSError):
        raise RuntimeError(
            "Database URL is invalid or uses an unsupported database "
            "backend, role, or TLS configuration for the configured "
            "environment."
        ) from None


_checkout_timing_lock = Lock()
_checkout_timing = {
    "count": 0,
    "total_seconds": 0.0,
    "max_seconds": 0.0,
    "over_10ms": 0,
}


def _install_checkout_timing(pool) -> None:
    """Temporarily measure total SQLAlchemy pool acquisition duration."""

    original_do_get = pool._do_get

    def timed_do_get():
        started = perf_counter()

        try:
            return original_do_get()

        finally:
            elapsed = perf_counter() - started

            with _checkout_timing_lock:
                _checkout_timing["count"] += 1
                _checkout_timing["total_seconds"] += elapsed

                if elapsed > _checkout_timing["max_seconds"]:
                    _checkout_timing["max_seconds"] = elapsed

                if elapsed >= 0.010:
                    _checkout_timing["over_10ms"] += 1

    pool._do_get = timed_do_get


def get_database_checkout_timing() -> dict[str, int | float]:
    """Return a snapshot of pool acquisition timing measurements."""

    with _checkout_timing_lock:
        result = dict(_checkout_timing)

    count = result["count"]

    result["average_ms"] = (
        result["total_seconds"] * 1000 / count
        if count
        else 0.0
    )

    result["max_ms"] = result["max_seconds"] * 1000
    result["total_ms"] = result["total_seconds"] * 1000

    return result


def reset_database_checkout_timing() -> None:
    """Reset temporary pool acquisition timing counters."""

    with _checkout_timing_lock:
        _checkout_timing.update({
            "count": 0,
            "total_seconds": 0.0,
            "max_seconds": 0.0,
            "over_10ms": 0,
        })


def get_session_factory() -> sessionmaker[Session]:
    global _engine, _session_factory

    if _session_factory is None:
        database_url = _get_database_url()

        _validate_database_url(database_url)

        engine_options = {
            "pool_pre_ping": True,
            "hide_parameters": True,
        }

        if make_url(database_url).get_backend_name() == "postgresql":
            engine_options.update(
                {
                    "pool_size": 15,
                    "max_overflow": 15,
                    "pool_timeout": 30,
                }
            )

        _engine = create_engine(
            database_url,
            **engine_options,
        )
        _install_checkout_timing(_engine.pool)

        _session_factory = sessionmaker(
            bind=_engine,
            autoflush=False,
            expire_on_commit=False,
        )

    return _session_factory


def get_database_pool_status() -> dict[str, int | str]:
    """Return a read-only snapshot of the existing database connection pool."""

    get_session_factory()

    if _engine is None:
        raise RuntimeError(
            "Database connection pool is not initialized."
        )

    pool = _engine.pool

    return {
        "pool_size": pool.size(),
        "checked_out": pool.checkedout(),
        "overflow": pool.overflow(),
        "checked_in": pool.checkedin(),
        "status": pool.status(),
    }


def get_database_identity() -> dict[str, str | int | None]:
    """Return the identity of the database used by the existing API engine."""

    get_session_factory()

    if _engine is None:
        raise RuntimeError(
            "Database connection pool is not initialized."
        )

    query = text(
        """
        SELECT
            current_database() AS database,
            current_user AS role,
            inet_server_addr()::text AS server_address,
            inet_server_port() AS server_port
        """
    )

    try:
        with _engine.connect() as connection:
            return dict(
                connection.execute(query).mappings().one()
            )

    except Exception:
        raise RuntimeError(
            "Database identity check failed."
        ) from None


def verify_database_connection() -> None:
    """Verify that the configured database accepts a real connection."""

    get_session_factory()

    if _engine is None:
        raise RuntimeError(
            "Database connectivity verification could not initialize."
        )

    try:
        with _engine.connect() as connection:
            result = connection.execute(text("SELECT 1"))

            if result.scalar_one() != 1:
                raise RuntimeError

    except Exception:
        raise RuntimeError(
            "Database connectivity check failed."
        ) from None


def dispose_database_engine() -> None:
    if _engine is not None:
        _engine.dispose()


def get_db() -> Generator[Session, None, None]:
    session = get_session_factory()()

    try:
        yield session

    finally:
        session.close()
