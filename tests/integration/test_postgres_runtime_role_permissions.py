import os
from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.orm import Session

import bamo.database.session as session_module
from bamo.database.models import Tenant


@pytest.fixture
def runtime_session_factory(monkeypatch):
    """Create BAMO's application session factory using the restricted role."""

    security_database_url = os.getenv("BAMO_SECURITY_APP_DATABASE_URL")

    if not security_database_url:
        pytest.skip(
            "Set BAMO_SECURITY_APP_DATABASE_URL to run "
            "runtime database permission tests."
        )

    parsed_url = make_url(security_database_url)

    runtime_url = parsed_url.set(
        drivername="postgresql+psycopg"
    ).render_as_string(hide_password=False)

    if parsed_url.database != "bamo_security_test":
        pytest.fail(
            "Safety check failed: runtime permission tests "
            "must use bamo_security_test."
        )

    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("DATABASE_URL", runtime_url)

    monkeypatch.setattr(session_module, "_engine", None)
    monkeypatch.setattr(session_module, "_session_factory", None)

    try:
        yield session_module.get_session_factory()
    finally:
        session_module.dispose_database_engine()


def test_application_session_uses_restricted_runtime_role(
    runtime_session_factory,
):
    """Verify the application uses the restricted runtime database role."""

    engine = runtime_session_factory.kw["bind"]

    with engine.connect() as connection:
        identity = connection.execute(
            text("SELECT current_user, current_database()")
        ).one()

        assert identity.current_user == "bamo_app"
        assert identity.current_database == "bamo_security_test"

        tenant_count = connection.execute(
            text("SELECT COUNT(*) FROM public.tenants")
        ).scalar_one()

        assert tenant_count >= 0

    probe_table = f"__bamo_runtime_probe_{uuid4().hex}"

    with pytest.raises(ProgrammingError):
        with engine.begin() as connection:
            connection.execute(
                text(
                    f"CREATE TABLE public.{probe_table} "
                    "(id INTEGER PRIMARY KEY)"
                )
            )

    with pytest.raises(ProgrammingError):
        with engine.begin() as connection:
            connection.execute(
                text(
                    "UPDATE public.alembic_version "
                    "SET version_num = version_num"
                )
            )


def test_runtime_role_can_insert_update_and_delete_tenant(
    runtime_session_factory,
):
    """Verify normal tenant writes work and can be rolled back."""

    tenant_id = uuid4()
    tenant_slug = f"runtime-permission-{tenant_id.hex}"

    with Session(runtime_session_factory.kw["bind"]) as db:
        try:
            tenant = Tenant(
                id=tenant_id,
                name="Runtime Permission Test",
                slug=tenant_slug,
            )

            db.add(tenant)
            db.flush()

            stored_tenant = db.get(Tenant, tenant_id)

            assert stored_tenant is not None
            assert stored_tenant.name == "Runtime Permission Test"

            stored_tenant.name = "Updated Runtime Permission Test"
            db.flush()

            assert stored_tenant.name == "Updated Runtime Permission Test"

            db.delete(stored_tenant)
            db.flush()

            assert db.get(Tenant, tenant_id) is None

            db.rollback()

            remaining_count = db.execute(
                text(
                    "SELECT COUNT(*) FROM public.tenants "
                    "WHERE id = :tenant_id"
                ),
                {"tenant_id": tenant_id},
            ).scalar_one()

            assert remaining_count == 0

        finally:
            db.rollback()


def test_runtime_role_has_least_privilege_default_acls(
    runtime_session_factory,
):
    """Verify default ACLs preserve required access without excess privileges."""

    engine = runtime_session_factory.kw["bind"]

    with engine.connect() as connection:
        identity = connection.execute(
            text("SELECT current_user, current_database()")
        ).one()

        assert identity.current_user == "bamo_app"
        assert identity.current_database == "bamo_security_test"

        rows = connection.execute(
            text(
                """
                SELECT
                    d.defaclobjtype AS object_type,
                    acl.privilege_type,
                    acl.is_grantable
                FROM pg_default_acl AS d
                JOIN pg_namespace AS n
                    ON n.oid = d.defaclnamespace
                CROSS JOIN LATERAL aclexplode(d.defaclacl) AS acl
                WHERE pg_get_userbyid(d.defaclrole) = 'bamo_migrator'
                  AND n.nspname = 'public'
                  AND acl.grantee = (
                      SELECT oid
                      FROM pg_roles
                      WHERE rolname = 'bamo_app'
                  )
                """
            )
        ).mappings().all()

    sequence_privileges = {
        row["privilege_type"]
        for row in rows
        if row["object_type"] == "S"
    }

    table_privileges = {
        row["privilege_type"]
        for row in rows
        if row["object_type"] == "r"
    }

    assert sequence_privileges == {"SELECT", "USAGE"}, (
        f"Unexpected default sequence privileges: {sequence_privileges}"
    )

    assert table_privileges == {
        "SELECT",
        "INSERT",
        "UPDATE",
        "DELETE",
    }, f"Unexpected default table privileges: {table_privileges}"

    assert all(not row["is_grantable"] for row in rows), (
        "Runtime role must not receive grantable default privileges."
    )
