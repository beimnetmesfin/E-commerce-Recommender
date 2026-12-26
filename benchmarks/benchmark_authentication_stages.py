import statistics
import time
from pathlib import Path

from dotenv import dotenv_values
from sqlalchemy import create_engine, select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker

from bamo.authentication.service import authenticate_api_key
from bamo.authentication.repository import get_api_key_by_hash
from bamo.core.security import hash_api_key
from bamo.database.models.tenant import Tenant
from bamo.database.session import get_db


KEY_FILE = Path(r"C:\bamo_backups\bamo_api_load_key.txt")
ITERATIONS = 300
WARMUP = 30

values = dotenv_values(".env")
database_url = values.get("BAMO_SECURITY_APP_DATABASE_URL")

if not database_url:
    raise RuntimeError("BAMO_SECURITY_APP_DATABASE_URL is missing.")

if not KEY_FILE.is_file():
    raise RuntimeError("Private benchmark key file is missing.")

raw_api_key = KEY_FILE.read_text(encoding="utf-8").strip()

if not raw_api_key:
    raise RuntimeError("Private benchmark key file is empty.")

url = make_url(database_url).set(
    drivername="postgresql+psycopg",
    database="bamo_perf_test",
)

engine = create_engine(
    url,
    pool_pre_ping=True,
    hide_parameters=True,
)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    expire_on_commit=False,
)

def percentile(values, percent):
    ordered = sorted(values)
    index = round((len(ordered) - 1) * percent / 100)
    return ordered[index]

def report(name, values):
    print(
        f"{name:<32} "
        f"median={statistics.median(values):8.3f} ms  "
        f"p95={percentile(values, 95):8.3f} ms  "
        f"p99={percentile(values, 99):8.3f} ms"
    )

def measure(name, operation):
    samples = []

    for index in range(WARMUP + ITERATIONS):
        start = time.perf_counter()
        operation()
        elapsed = (time.perf_counter() - start) * 1000

        if index >= WARMUP:
            samples.append(elapsed)

    report(name, samples)

try:
    with engine.connect() as connection:
        database_name = connection.execute(
            select(1)
        ).scalar_one()

        actual_database = connection.exec_driver_sql(
            "SELECT current_database()"
        ).scalar_one()

        actual_role = connection.exec_driver_sql(
            "SELECT current_user"
        ).scalar_one()

    if actual_database != "bamo_perf_test":
        raise RuntimeError("Refusing to benchmark a non-test database.")

    print("Database:", actual_database)
    print("Role:", actual_role)
    print("Iterations:", ITERATIONS)
    print("Warmup:", WARMUP)

    key_hash = hash_api_key(raw_api_key)

    with SessionLocal() as session:
        api_key_record = get_api_key_by_hash(session, key_hash)

        if api_key_record is None:
            raise RuntimeError("Benchmark API key was not found.")

        tenant_id = api_key_record.tenant_id

        tenant = session.scalar(
            select(Tenant).where(Tenant.id == tenant_id)
        )

        if tenant is None or not tenant.is_active:
            raise RuntimeError("Benchmark tenant is not active.")

        print("Benchmark tenant:", tenant.slug)
        print("API key valid: yes")

    print("\n--- Individual stage measurements ---")

    measure(
        "SHA-256 hashing",
        lambda: hash_api_key(raw_api_key),
    )

    def measure_key_lookup():
        with SessionLocal() as session:
            get_api_key_by_hash(session, key_hash)

    measure(
        "API-key database lookup",
        measure_key_lookup,
    )

    def measure_tenant_lookup():
        with SessionLocal() as session:
            session.scalar(
                select(Tenant).where(Tenant.id == tenant_id)
            )

    measure(
        "Tenant database lookup",
        measure_tenant_lookup,
    )

    def measure_update_commit():
        with SessionLocal() as session:
            record = get_api_key_by_hash(session, key_hash)

            if record is None or not record.is_active:
                raise RuntimeError("API key became invalid.")

            from datetime import datetime, timezone
            record.last_used_at = datetime.now(timezone.utc)
            session.commit()

    measure(
        "API-key lookup + update + commit",
        measure_update_commit,
    )

    def measure_full_authentication():
        with SessionLocal() as session:
            authenticate_api_key(
                db=session,
                raw_api_key=raw_api_key,
            )
            session.commit()

    print("\n--- Complete authentication measurement ---")

    measure(
        "Complete authentication + commit",
        measure_full_authentication,
    )

    print("\nDiagnostic completed successfully.")

finally:
    engine.dispose()
    raw_api_key = None
