
import os
from collections.abc import Generator

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.orm import Session, sessionmaker


load_dotenv()


_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


def _validate_database_url(database_url: str) -> None:
    """Validate the database URL without exposing connection credentials."""

    try:
        parsed_url = make_url(database_url)
        backend = parsed_url.get_backend_name()

        if backend not in {"sqlite", "postgresql"}:
            raise ValueError

        app_env = os.getenv("APP_ENV", "development").strip().lower()

        if app_env == "production" and backend != "postgresql":
            raise ValueError

    except (ArgumentError, ValueError, TypeError):
        raise RuntimeError(
            "DATABASE_URL is invalid or uses an unsupported database "
            "backend for the configured environment."
        ) from None


def get_session_factory() -> sessionmaker[Session]:
    """Create and return the shared SQLAlchemy session factory."""

    global _engine, _session_factory

    if _session_factory is None:
        database_url = os.getenv("DATABASE_URL")

        if not database_url:
            raise RuntimeError(
                "DATABASE_URL environment variable is not configured."
            )

        _validate_database_url(database_url)

        _engine = create_engine(
            database_url,
            pool_pre_ping=True,
            hide_parameters=True,
        )

        _session_factory = sessionmaker(
            bind=_engine,
            autoflush=False,
            expire_on_commit=False,
        )

    return _session_factory


def dispose_database_engine() -> None:
    """Dispose pooled database connections when the process shuts down."""

    if _engine is not None:
        _engine.dispose()


def get_db() -> Generator[Session, None, None]:
    """Provide a database session and always close it after the request."""

    session = get_session_factory()()

    try:
        yield session
    finally:
        session.close()
