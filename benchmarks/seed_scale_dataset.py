import random
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from uuid import NAMESPACE_URL, UUID, uuid5

from dotenv import dotenv_values
from sqlalchemy import create_engine, insert, select, text
from sqlalchemy.engine import make_url

from bamo.database.models import Customer, Event, Product, Tenant


TENANT_SLUG = "bamo-scale-performance-20261225"
TENANT_NAME = "BAMO Scale Performance Benchmark"

PRODUCT_COUNT = 10_000
CUSTOMER_COUNT = 5_000
EVENT_COUNT = 250_000

EXPECTED_INITIAL_COUNTS = (1_000, 500, 10_000)
BATCH_SIZE = 1_000

SEED = 20261225
NAMESPACE = NAMESPACE_URL

CATEGORIES = [
    "Electronics",
    "Clothing",
    "Home",
    "Books",
    "Beauty",
    "Sports",
    "Food",
    "Furniture",
    "Accessories",
    "Toys",
]

EVENT_TYPES = [
    "view",
    "click",
    "like",
    "add_to_cart",
    "purchase",
]

EVENT_WEIGHTS = [55, 20, 10, 10, 5]


def stable_uuid(value: str) -> UUID:
    return uuid5(NAMESPACE, value)


def insert_batches(connection, table, rows):
    inserted = 0
    batch = []

    for row in rows:
        batch.append(row)

        if len(batch) == BATCH_SIZE:
            connection.execute(insert(table), batch)
            inserted += len(batch)
            batch.clear()

    if batch:
        connection.execute(insert(table), batch)
        inserted += len(batch)

    return inserted


def generate_products(tenant_id, start, stop, now):
    for i in range(start, stop):
        rng = random.Random(SEED + i)

        created_at = now - timedelta(days=30, minutes=i)

        yield {
            "id": stable_uuid(f"{TENANT_SLUG}:product:{i}"),
            "tenant_id": tenant_id,
            "external_id": f"SCALE-PRODUCT-{i:06d}",
            "title": f"Benchmark Product {i:06d}",
            "description": f"Synthetic product description for item {i}.",
            "category": CATEGORIES[i % len(CATEGORIES)],
            "subcategory": f"Subcategory-{i % 20:02d}",
            "price": Decimal(rng.randint(100, 250000)) / Decimal("100"),
            "currency": "ETB",
            "stock": rng.randint(1, 500),
            "image_url": None,
            "is_active": True,
            "created_at": created_at,
            "updated_at": created_at,
        }


def generate_customers(tenant_id, start, stop, now):
    for i in range(start, stop):
        yield {
            "id": stable_uuid(f"{TENANT_SLUG}:customer:{i}"),
            "tenant_id": tenant_id,
            "external_id": f"SCALE-CUSTOMER-{i:06d}",
            "email": f"scale-customer-{i:06d}@example.invalid",
            "display_name": f"Benchmark Customer {i:06d}",
            "is_active": True,
            "created_at": now - timedelta(days=i % 180),
            "updated_at": now,
        }


def generate_events(
    tenant_id,
    product_ids,
    customer_ids,
    start,
    stop,
    now,
):
    for i in range(start, stop):
        rng = random.Random(SEED + i)

        product_index = i % len(product_ids)
        customer_index = rng.randrange(len(customer_ids))

        occurred_at = now - timedelta(
            seconds=rng.randrange(0, 7 * 24 * 60 * 60)
        )

        event_type = rng.choices(
            EVENT_TYPES,
            weights=EVENT_WEIGHTS,
            k=1,
        )[0]

        yield {
            "id": stable_uuid(f"{TENANT_SLUG}:event:{i}"),
            "tenant_id": tenant_id,
            "customer_id": customer_ids[customer_index],
            "product_id": product_ids[product_index],
            "event_type": event_type,
            "session_id": f"scale-session-{customer_index:05d}",
            "event_metadata": {
                "source": "synthetic_performance_dataset",
                "seed": SEED,
            },
            "occurred_at": occurred_at,
            "created_at": occurred_at,
        }


def get_counts(connection, tenant_id):
    return connection.execute(
        text("""
            SELECT
                (SELECT COUNT(*) FROM products
                 WHERE tenant_id = :tenant_id),
                (SELECT COUNT(*) FROM customers
                 WHERE tenant_id = :tenant_id),
                (SELECT COUNT(*) FROM events
                 WHERE tenant_id = :tenant_id)
        """),
        {"tenant_id": tenant_id},
    ).one()


def main():
    now = datetime.now(timezone.utc)

    values = dotenv_values(".env")
    raw_url = values.get("BAMO_SECURITY_MIGRATION_DATABASE_URL")

    if not raw_url:
        raise RuntimeError("Migration database URL is not configured.")

    url = make_url(raw_url).set(
        drivername="postgresql+psycopg",
        database="bamo_perf_test",
    )

    if url.database != "bamo_perf_test":
        raise RuntimeError("Database safety check failed.")

    engine = create_engine(url, pool_pre_ping=True)

    try:
        with engine.begin() as connection:
            identity = connection.execute(
                text("SELECT current_database(), current_user")
            ).one()

            if identity != ("bamo_perf_test", "bamo_migrator"):
                raise RuntimeError(
                    "Expected bamo_perf_test using bamo_migrator."
                )

            tenant = connection.execute(
                select(
                    Tenant.id,
                    Tenant.name,
                    Tenant.slug,
                    Tenant.max_products,
                ).where(Tenant.slug == TENANT_SLUG)
            ).mappings().one_or_none()

            if tenant is None or tenant["name"] != TENANT_NAME:
                raise RuntimeError("Dedicated benchmark tenant mismatch.")

            tenant_id = tenant["id"]

            if tenant["max_products"] < PRODUCT_COUNT:
                raise RuntimeError("Tenant product limit is too low.")

            current_counts = get_counts(connection, tenant_id)

            print("Database:", identity[0])
            print("Role:", identity[1])
            print("Tenant:", tenant_id)
            print("Current counts:", current_counts)

            target_counts = (
                PRODUCT_COUNT,
                CUSTOMER_COUNT,
                EVENT_COUNT,
            )

            if current_counts == target_counts:
                print("Medium dataset already exists. Nothing to insert.")
                return

            if current_counts != EXPECTED_INITIAL_COUNTS:
                raise RuntimeError(
                    "Unexpected starting counts. "
                    "Expected the verified small dataset. "
                    "No records will be inserted."
                )

            product_ids = [
                stable_uuid(f"{TENANT_SLUG}:product:{i}")
                for i in range(PRODUCT_COUNT)
            ]

            customer_ids = [
                stable_uuid(f"{TENANT_SLUG}:customer:{i}")
                for i in range(CUSTOMER_COUNT)
            ]

            print("\nAdding products...")
            product_inserted = insert_batches(
                connection,
                Product.__table__,
                generate_products(
                    tenant_id,
                    EXPECTED_INITIAL_COUNTS[0],
                    PRODUCT_COUNT,
                    now,
                ),
            )
            print("Additional products:", product_inserted)

            print("\nAdding customers...")
            customer_inserted = insert_batches(
                connection,
                Customer.__table__,
                generate_customers(
                    tenant_id,
                    EXPECTED_INITIAL_COUNTS[1],
                    CUSTOMER_COUNT,
                    now,
                ),
            )
            print("Additional customers:", customer_inserted)

            print("\nAdding events...")
            event_inserted = insert_batches(
                connection,
                Event.__table__,
                generate_events(
                    tenant_id,
                    product_ids,
                    customer_ids,
                    EXPECTED_INITIAL_COUNTS[2],
                    EVENT_COUNT,
                    now,
                ),
            )
            print("Additional events:", event_inserted)

            expected_inserted = (
                PRODUCT_COUNT - EXPECTED_INITIAL_COUNTS[0],
                CUSTOMER_COUNT - EXPECTED_INITIAL_COUNTS[1],
                EVENT_COUNT - EXPECTED_INITIAL_COUNTS[2],
            )

            actual_inserted = (
                product_inserted,
                customer_inserted,
                event_inserted,
            )

            if actual_inserted != expected_inserted:
                raise RuntimeError(
                    f"Unexpected inserted counts: {actual_inserted}"
                )

            final_counts = get_counts(connection, tenant_id)

            if final_counts != target_counts:
                raise RuntimeError(
                    f"Final count verification failed: {final_counts}"
                )

            print("\nMedium dataset verified inside transaction.")
            print("Products:", final_counts[0])
            print("Customers:", final_counts[1])
            print("Events:", final_counts[2])

        print("\nMedium-stage transaction committed successfully.")

    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
