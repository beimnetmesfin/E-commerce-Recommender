
import os
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]


def run_alembic_offline(env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "alembic",
            "upgrade",
            "head",
            "--sql",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_runtime_database_url_cannot_replace_migration_url():
    env = os.environ.copy()

    env["DATABASE_URL"] = (
        "postgresql+psycopg://runtime_user:placeholder"
        "@localhost:5432/bamo_db"
    )

    # An explicitly empty value prevents .env from supplying a URL.
    env["BAMO_MIGRATION_DATABASE_URL"] = ""

    result = run_alembic_offline(env)

    assert result.returncode != 0
    assert "BAMO_MIGRATION_DATABASE_URL" in result.stderr
    assert "is not configured" in result.stderr

    # The runtime connection must never be accepted as a fallback.
    assert "Generating static SQL" not in result.stderr


def test_dedicated_migration_url_generates_offline_sql():
    env = os.environ.copy()

    env["DATABASE_URL"] = (
        "postgresql+psycopg://runtime_user:placeholder"
        "@localhost:5432/bamo_db"
    )

    env["BAMO_MIGRATION_DATABASE_URL"] = (
        "postgresql+psycopg://migration_user:placeholder"
        "@localhost:5432/bamo_security_test"
    )

    result = run_alembic_offline(env)

    assert result.returncode == 0, (
        f"Alembic offline generation failed.\n"
        f"STDOUT:\n{result.stdout}\n"
        f"STDERR:\n{result.stderr}"
    )

    assert "CREATE TABLE tenants" in result.stdout
    assert "CREATE TABLE api_keys" in result.stdout
    assert "CREATE TABLE products" in result.stdout
    assert "CREATE TABLE orders" in result.stdout
    assert "CREATE TABLE order_items" in result.stdout
    assert "c8f4a2d91e73" in result.stdout
