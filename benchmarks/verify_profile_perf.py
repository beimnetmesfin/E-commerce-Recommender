from pathlib import Path

from dotenv import dotenv_values
from sqlalchemy import create_engine, func, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from bamo.database.models import Customer, Event, Product, Tenant


ROOT = Path(r"C:\yebuna-recommender")
DATABASE_NAME = "bamo_perf_test"
TENANT_SLUG = "bamo-profile-performance-benchmark"

EXPECTED = {
    "profile-customer-2": 2,
    "profile-customer-10": 10,
    "profile-customer-50": 50,
    "profile-customer-100": 100,
    "profile-customer-150": 150,
}


env = dotenv_values(ROOT / ".env")
raw_url = env.get("BAMO_MIGRATION_DATABASE_URL")

if not raw_url:
    raise RuntimeError("BAMO_MIGRATION_DATABASE_URL is missing.")

url = make_url(raw_url).set(
    drivername="postgresql+psycopg",
    database=DATABASE_NAME,
)

if url.username != "bamo_migrator":
    raise RuntimeError("Unexpected database role.")

if url.host not in ("localhost", "127.0.0.1"):
    raise RuntimeError("Unexpected database host.")

engine = create_engine(url, pool_pre_ping=True)

try:
    with Session(engine) as session:
        with session.begin():
            session.execute(text("SET TRANSACTION READ ONLY"))

            identity = session.execute(text("""
                SELECT
                    current_database(),
                    current_user,
                    current_setting('transaction_read_only')
            """)).one()

            print("========== DATABASE SAFETY ==========")
            print(f"Database: {identity[0]}")
            print(f"Role: {identity[1]}")
            print(f"Read only: {identity[2]}")

            if identity != (DATABASE_NAME, "bamo_migrator", "on"):
                raise RuntimeError("Database safety check failed.")

            tenant = session.scalar(
                select(Tenant).where(Tenant.slug == TENANT_SLUG)
            )

            if tenant is None:
                raise RuntimeError("Benchmark tenant not found.")

            print("\n========== TABLE COUNTS ==========")

            for name, model in [
                ("tenants", Tenant),
                ("products", Product),
                ("customers", Customer),
                ("events", Event),
            ]:
                count = session.scalar(
                    select(func.count()).select_from(model)
                )
                print(f"{name}: {count}")

            print("\n========== CUSTOMER HISTORY VERIFICATION ==========")

            rows = session.execute(
                select(
                    Customer.external_id,
                    func.count(func.distinct(Event.product_id)),
                )
                .join(
                    Event,
                    (Event.customer_id == Customer.id)
                    & (Event.tenant_id == Customer.tenant_id),
                )
                .join(
                    Product,
                    (Product.id == Event.product_id)
                    & (Product.tenant_id == Event.tenant_id),
                )
                .where(Customer.tenant_id == tenant.id)
                .group_by(Customer.external_id)
                .order_by(Customer.external_id)
            ).all()

            actual = dict(rows)

            for customer_id, expected_count in EXPECTED.items():
                actual_count = actual.get(customer_id, 0)
                status = "PASS" if actual_count == expected_count else "FAIL"

                print(
                    f"{status}: {customer_id}: "
                    f"{actual_count} distinct products "
                    f"(expected {expected_count})"
                )

                if actual_count != expected_count:
                    raise RuntimeError(
                        f"History verification failed for {customer_id}."
                    )

            if len(actual) != len(EXPECTED):
                raise RuntimeError("Unexpected benchmark customer count.")

            print("\nAll benchmark data checks passed.")

finally:
    engine.dispose()
