from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID, uuid5

from dotenv import dotenv_values
from sqlalchemy import create_engine, func, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from bamo.database.models import Customer, Event, Product, Tenant


PROJECT_ROOT = Path(r"C:\yebuna-recommender")
DATABASE_NAME = "bamo_perf_test"
TENANT_NAMESPACE = UUID("c1b8a25a-69b2-4a75-a4c8-9d72d5e2f301")

HISTORY_SIZES = [2, 10, 50, 100, 150]

CATEGORIES = [
    ("Electronics", "Mobile Accessories"),
    ("Home and Kitchen", "Kitchen Tools"),
    ("Clothing", "Casual Wear"),
    ("Books", "Technology"),
    ("Sports", "Fitness"),
    ("Beauty", "Personal Care"),
]


def build_database_url():
    env = dotenv_values(PROJECT_ROOT / ".env")
    raw_url = env.get("BAMO_MIGRATION_DATABASE_URL")

    if not raw_url:
        raise RuntimeError(
            "BAMO_MIGRATION_DATABASE_URL is missing from .env."
        )

    url = make_url(raw_url).set(
        drivername="postgresql+psycopg",
        database=DATABASE_NAME,
    )

    if url.username != "bamo_migrator":
        raise RuntimeError("Expected the bamo_migrator role.")

    if url.host not in ("localhost", "127.0.0.1"):
        raise RuntimeError("Unexpected database host.")

    return url


def main():
    database_url = build_database_url()
    engine = create_engine(database_url, pool_pre_ping=True)

    tenant_id = uuid5(TENANT_NAMESPACE, "profile-performance-tenant")
    tenant_slug = "bamo-profile-performance-benchmark"

    try:
        with Session(engine) as session:
            with session.begin():
                identity = session.execute(text("""
                    SELECT current_database(), current_user
                """)).one()

                print("========== DATABASE SAFETY CHECK ==========")
                print(f"Database: {identity[0]}")
                print(f"Role: {identity[1]}")

                if identity != (DATABASE_NAME, "bamo_migrator"):
                    raise RuntimeError(
                        "Database identity mismatch. Refusing to seed."
                    )

                counts = {
                    "tenants": session.scalar(
                        select(func.count()).select_from(Tenant)
                    ),
                    "products": session.scalar(
                        select(func.count()).select_from(Product)
                    ),
                    "customers": session.scalar(
                        select(func.count()).select_from(Customer)
                    ),
                    "events": session.scalar(
                        select(func.count()).select_from(Event)
                    ),
                }

                print("\n========== EXISTING TABLE COUNTS ==========")
                for table, count in counts.items():
                    print(f"{table}: {count}")

                if any(count != 0 for count in counts.values()):
                    raise RuntimeError(
                        "Benchmark tables are not empty. "
                        "No data was inserted."
                    )

                tenant = Tenant(
                    id=tenant_id,
                    name="BAMO Profile Performance Benchmark",
                    slug=tenant_slug,
                    is_active=True,
                    max_products=100000,
                )
                session.add(tenant)
                session.flush()

                customers = []
                for history_size in HISTORY_SIZES:
                    customer_id = uuid5(
                        TENANT_NAMESPACE,
                        f"customer-history-{history_size}",
                    )

                    customers.append(
                        Customer(
                            id=customer_id,
                            tenant_id=tenant_id,
                            external_id=f"profile-customer-{history_size}",
                            email=None,
                            display_name=(
                                f"Benchmark Customer {history_size}"
                            ),
                            is_active=True,
                        )
                    )

                session.add_all(customers)
                session.flush()

                products = []
                events = []
                product_number = 0
                base_time = datetime.now(timezone.utc)

                for history_size, customer in zip(
                    HISTORY_SIZES,
                    customers,
                ):
                    for history_position in range(history_size):
                        product_number += 1

                        product_id = uuid5(
                            TENANT_NAMESPACE,
                            f"product-{product_number}",
                        )

                        category, subcategory = CATEGORIES[
                            (product_number - 1) % len(CATEGORIES)
                        ]

                        products.append(
                            Product(
                                id=product_id,
                                tenant_id=tenant_id,
                                external_id=(
                                    f"profile-benchmark-product-"
                                    f"{product_number}"
                                ),
                                title=(
                                    f"Benchmark {category} Product "
                                    f"{product_number}"
                                ),
                                description=(
                                    "A representative product used to "
                                    "measure customer profile construction "
                                    "and semantic embedding performance."
                                ),
                                category=category,
                                subcategory=subcategory,
                                price=100 + product_number,
                                currency="ETB",
                                stock=10,
                                is_active=True,
                            )
                        )

                        event_types = [
                            "view",
                            "click",
                            "like",
                            "add_to_cart",
                            "purchase",
                        ]

                        events.append(
                            Event(
                                id=uuid5(
                                    TENANT_NAMESPACE,
                                    f"event-{product_number}",
                                ),
                                tenant_id=tenant_id,
                                customer_id=customer.id,
                                product_id=product_id,
                                event_type=event_types[
                                    history_position % len(event_types)
                                ],
                                session_id=(
                                    f"profile-session-{history_size}"
                                ),
                                event_metadata={
                                    "benchmark": True,
                                    "history_size": history_size,
                                },
                                occurred_at=(
                                    base_time
                                    - timedelta(
                                        minutes=product_number
                                    )
                                ),
                            )
                        )

                session.add_all(products)
                session.flush()

                session.add_all(events)
                session.flush()

                final_counts = {
                    "tenants": session.scalar(
                        select(func.count()).select_from(Tenant)
                    ),
                    "products": session.scalar(
                        select(func.count()).select_from(Product)
                    ),
                    "customers": session.scalar(
                        select(func.count()).select_from(Customer)
                    ),
                    "events": session.scalar(
                        select(func.count()).select_from(Event)
                    ),
                }

                print("\n========== SEEDED RECORD COUNTS ==========")
                for table, count in final_counts.items():
                    print(f"{table}: {count}")

                expected = {
                    "tenants": 1,
                    "products": sum(HISTORY_SIZES),
                    "customers": len(HISTORY_SIZES),
                    "events": sum(HISTORY_SIZES),
                }

                if final_counts != expected:
                    raise RuntimeError(
                        f"Unexpected counts: {final_counts}"
                    )

                print("\n========== CUSTOMER HISTORY PLAN ==========")
                for history_size, customer in zip(
                    HISTORY_SIZES,
                    customers,
                ):
                    print(
                        f"{customer.display_name}: "
                        f"{history_size} distinct products"
                    )

        print("\nSeed transaction committed successfully.")

    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
