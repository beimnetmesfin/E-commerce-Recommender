import os

import pytest
from sqlalchemy.engine import make_url


EXPECTED_TEST_DATABASES = {
    "BAMO_TEST_DATABASE_URL": "bamo_test",
    "BAMO_SECURITY_APP_DATABASE_URL": "bamo_security_test",
}


def validate_postgres_test_url(
    variable_name: str,
    database_url: str,
    expected_database: str,
) -> None:
    """Reject unsafe PostgreSQL test URLs before an engine is created."""

    try:
        parsed_url = make_url(database_url)
    except Exception:
        raise ValueError(
            f"{variable_name} is not a valid SQLAlchemy database URL."
        ) from None

    if parsed_url.drivername not in {
        "postgresql",
        "postgresql+psycopg",
        "postgresql+psycopg2",
    }:
        raise ValueError(
            f"{variable_name} must use a PostgreSQL driver."
        )

    if parsed_url.database != expected_database:
        raise ValueError(
            f"{variable_name} must target "
            f"{expected_database}, not another database."
        )


@pytest.fixture(autouse=True)
def protect_postgres_integration_test_databases():
    """Validate configured PostgreSQL test URLs before test fixtures run."""

    for variable_name, expected_database in EXPECTED_TEST_DATABASES.items():
        database_url = os.getenv(variable_name)

        # Existing tests skip themselves when their URL is not configured.
        if not database_url:
            continue

        try:
            validate_postgres_test_url(
                variable_name,
                database_url,
                expected_database,
            )
        except ValueError as error:
            pytest.fail(
                f"PostgreSQL integration test database safety check failed: "
                f"{error}",
                pytrace=False,
            )
