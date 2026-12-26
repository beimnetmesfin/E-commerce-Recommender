import pytest

from conftest import validate_postgres_test_url


def test_accepts_dedicated_bamo_test_database_url():
    validate_postgres_test_url(
        "BAMO_TEST_DATABASE_URL",
        "postgresql+psycopg://test_user:test_password@localhost/bamo_test",
        "bamo_test",
    )


def test_accepts_dedicated_security_test_database_url():
    validate_postgres_test_url(
        "BAMO_SECURITY_APP_DATABASE_URL",
        "postgresql://test_user:test_password@localhost/bamo_security_test",
        "bamo_security_test",
    )


def test_rejects_application_database_before_engine_creation():
    with pytest.raises(ValueError, match="must target bamo_test"):
        validate_postgres_test_url(
            "BAMO_TEST_DATABASE_URL",
            "postgresql://test_user:test_password@localhost/bamo_db",
            "bamo_test",
        )


def test_rejects_invalid_database_url():
    with pytest.raises(ValueError, match="not a valid SQLAlchemy"):
        validate_postgres_test_url(
            "BAMO_TEST_DATABASE_URL",
            "not-a-database-url",
            "bamo_test",
        )


def test_rejects_non_postgresql_database_url():
    with pytest.raises(ValueError, match="must use a PostgreSQL driver"):
        validate_postgres_test_url(
            "BAMO_TEST_DATABASE_URL",
            "sqlite:///bamo_test.db",
            "bamo_test",
        )
