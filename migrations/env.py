import os
from logging.config import fileConfig

from alembic import context
from dotenv import load_dotenv
from sqlalchemy import engine_from_config, pool
from sqlalchemy.engine import make_url

from bamo.database.base import Base
from bamo.database.models import Tenant, APIKey


# Load .env without overwriting environment variables supplied by the shell.
load_dotenv(override=False)

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


# Alembic must use a dedicated migration database identity.
# Never fall back to the runtime DATABASE_URL.
migration_database_url = os.getenv("BAMO_MIGRATION_DATABASE_URL")

if not migration_database_url:
    raise RuntimeError(
        "BAMO_MIGRATION_DATABASE_URL environment variable "
        "is not configured. Alembic migrations require a "
        "dedicated migration database connection."
    )


# Use Psycopg 3 when the URL does not specify a PostgreSQL driver.
parsed_migration_url = make_url(migration_database_url)

if parsed_migration_url.drivername in ("postgresql", "postgres"):
    parsed_migration_url = parsed_migration_url.set(
        drivername="postgresql+psycopg"
    )

config.set_main_option(
    "sqlalchemy.url",
    parsed_migration_url.render_as_string(
        hide_password=False
    ).replace("%", "%%"),
)


def run_migrations_offline() -> None:
    url = config.get_main_option("sqlalchemy.url")

    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
