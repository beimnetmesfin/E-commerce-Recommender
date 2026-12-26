
import json
import statistics
import time
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from uuid import UUID, uuid5

from dotenv import dotenv_values
from sqlalchemy import create_engine, event, func, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from bamo.database.models import (
    Event,
    Order,
    OrderItem,
    Product,
    Tenant,
)
from bamo.recommendation.analytics.repository import (
    get_frequently_bought_together,
    get_trending_products,
)


ROOT = Path(r"C:\yebuna-recommender")
DATABASE_NAME = "bamo_perf_test"
EXPECTED_ROLE = "bamo_migrator"

NAMESPACE = UUID("9c28e4a3-27b5-4a4c-b0b1-81a8e52b10d9")
TENANT_SLUG = "bamo-analytics-query-benchmark"

PRODUCT_COUNT = 1000
EVENT_COUNT = 12000
ORDER_COUNT = 2500

# Intentionally skew event distribution so product 0 is
# predictably among the top trending products.
TARGET_EVENT_COUNT = 1200

WARMUP_RUNS = 3
MEASURED_RUNS = 15

TRENDING_LIMIT = 50
FBT_LIMIT = 50
FBT_MIN_SUPPORT = 2


@dataclass(frozen=True)
class FixtureConfig:
    product_count: int = PRODUCT_COUNT
    event_count: int = EVENT_COUNT
    order_count: int = ORDER_COUNT
    target_event_count: int = TARGET_EVENT_COUNT
    namespace: UUID = NAMESPACE
    tenant_slug: str = TENANT_SLUG
    order_catalog_start: int = 100
    order_catalog_size: int = 800

    def __post_init__(self):
        if self.product_count < 32:
            raise ValueError(
                "product_count must be at least 32."
            )

        if self.event_count < 1:
            raise ValueError(
                "event_count must be positive."
            )

        if not 0 <= self.target_event_count <= self.event_count:
            raise ValueError(
                "target_event_count must be between zero "
                "and event_count."
            )

        if self.order_count < 0:
            raise ValueError(
                "order_count cannot be negative."
            )

        if self.order_catalog_start < 31:
            raise ValueError(
                "order_catalog_start must be at least 31 "
                "to avoid recurring companion products."
            )

        if self.order_catalog_size < 1:
            raise ValueError(
                "order_catalog_size must be positive."
            )

        if (
            self.order_catalog_start + self.order_catalog_size
            > self.product_count
        ):
            raise ValueError(
                "The order catalog range exceeds product_count."
            )

        if not self.tenant_slug or len(self.tenant_slug) > 100:
            raise ValueError(
                "tenant_slug must contain 1 to 100 characters."
            )

BASELINE_COUNTS = {
    "tenants": 1,
    "products": 312,
    "events": 312,
    "orders": 0,
    "order_items": 0,
}


def build_database_url():
    raw_url = dotenv_values(
        ROOT / ".env"
    ).get("BAMO_MIGRATION_DATABASE_URL")

    if not raw_url:
        raise RuntimeError(
            "BAMO_MIGRATION_DATABASE_URL missing from .env."
        )

    url = make_url(raw_url).set(
        drivername="postgresql+psycopg",
        database=DATABASE_NAME,
    )

    if url.username != EXPECTED_ROLE:
        raise RuntimeError(
            f"Expected database role {EXPECTED_ROLE}."
        )

    if url.host not in {"localhost", "127.0.0.1"}:
        raise RuntimeError(
            "Unexpected database host. Refusing benchmark."
        )

    if url.database != DATABASE_NAME:
        raise RuntimeError(
            "Unexpected database name. Refusing benchmark."
        )

    return url


def get_counts(session):
    return {
        "tenants": session.scalar(
            select(func.count()).select_from(Tenant)
        ),
        "products": session.scalar(
            select(func.count()).select_from(Product)
        ),
        "events": session.scalar(
            select(func.count()).select_from(Event)
        ),
        "orders": session.scalar(
            select(func.count()).select_from(Order)
        ),
        "order_items": session.scalar(
            select(func.count()).select_from(OrderItem)
        ),
    }


def verify_identity(session):
    identity = session.execute(
        text(
            """
            SELECT current_database(),
                   current_user,
                   current_setting('transaction_read_only')
            """
        )
    ).one()

    expected = (
        DATABASE_NAME,
        EXPECTED_ROLE,
        "off",
    )

    print("========== DATABASE IDENTITY ==========")
    print(identity)

    if identity != expected:
        raise RuntimeError(
            f"Unexpected database identity: {identity}"
        )


def percentile_95(samples):
    ordered = sorted(samples)
    index = min(
        len(ordered) - 1,
        int(len(ordered) * 0.95),
    )
    return ordered[index]


def benchmark_query(name, query_function):
    for _ in range(WARMUP_RUNS):
        query_function()

    samples = []
    result_count = None

    for _ in range(MEASURED_RUNS):
        started = time.perf_counter()

        results = query_function()

        elapsed_ms = (
            time.perf_counter() - started
        ) * 1000

        samples.append(elapsed_ms)

        if result_count is None:
            result_count = len(results)

        if len(results) != result_count:
            raise RuntimeError(
                f"{name} returned inconsistent result counts."
            )

    return {
        "query": name,
        "warmup_runs": WARMUP_RUNS,
        "measured_runs": MEASURED_RUNS,
        "result_count": result_count,
        "median_ms": round(
            statistics.median(samples),
            3,
        ),
        "min_ms": round(min(samples), 3),
        "max_ms": round(max(samples), 3),
        "p95_ms": round(
            percentile_95(samples),
            3,
        ),
        "samples_ms": [
            round(sample, 3)
            for sample in samples
        ],
    }


def seed_fixture(session, report, config=None):
    if config is None:
        config = FixtureConfig()

    if not isinstance(config, FixtureConfig):
        raise TypeError(
            'config must be a FixtureConfig instance.'
        )

    tenant_id = uuid5(
        config.namespace,
        "analytics-tenant",
    )

    tenant = Tenant(
        id=tenant_id,
        name="BAMO Analytics Query Benchmark",
        slug=config.tenant_slug,
        is_active=True,
        max_products=config.product_count + 100,
    )

    session.add(tenant)
    session.flush()

    products = []

    for index in range(config.product_count):
        product_id = uuid5(
            config.namespace,
            f"analytics-product-{index}",
        )

        products.append(
            Product(
                id=product_id,
                tenant_id=tenant_id,
                external_id=f"analytics-product-{index}",
                title=f"Analytics Benchmark Product {index}",
                description=(
                    "Deterministic synthetic catalog product "
                    "for query performance testing."
                ),
                category=f"Category-{index % 20}",
                subcategory=f"Subcategory-{index % 10}",
                price=Decimal("100.00"),
                currency="ETB",
                stock=50,
                is_active=True,
            )
        )

    session.add_all(products)
    session.flush()

    event_types = (
        "view",
        "click",
        "like",
        "add_to_cart",
        "purchase",
    )

    base_time = datetime.now(timezone.utc)
    events = []

    for index in range(config.event_count):
        if index < config.target_event_count:
            product_index = 0
        else:
            product_index = (
                1
                + (
                    (index - config.target_event_count)
                    % (config.product_count - 1)
                )
            )

        events.append(
            Event(
                id=uuid5(
                    config.namespace,
                    f"analytics-event-{index}",
                ),
                tenant_id=tenant_id,
                customer_id=None,
                product_id=products[product_index].id,
                event_type=event_types[index % len(event_types)],
                session_id=f"analytics-session-{index // 5}",
                event_metadata={"benchmark": True},
                occurred_at=(
                    base_time
                    - timedelta(minutes=index % 10000)
                ),
            )
        )

    session.add_all(events)
    session.flush()

    orders = []
    order_items = []

    target = products[0]

    for order_index in range(config.order_count):
        order_id = uuid5(
            config.namespace,
            f"analytics-order-{order_index}",
        )

        selected_products = []

        # Every second order contains the target product.
        if order_index % 2 == 0:
            selected_products.append(target)

            # Recurring companion products create meaningful support.
            selected_products.append(
                products[1 + (order_index % 10)]
            )

            selected_products.append(
                products[11 + (order_index % 20)]
            )

        # Add a varying catalog product to broaden the workload.
        selected_products.append(
            products[
                config.order_catalog_start
                + (order_index % config.order_catalog_size)
            ]
        )

        # Remove duplicate products in case selections overlap.
        unique_products = {
            product.id: product
            for product in selected_products
        }

        selected_products = list(
            unique_products.values()
        )

        quantity = 1
        unit_price = Decimal("10.00")

        subtotal = (
            unit_price
            * quantity
            * len(selected_products)
        )

        order = Order(
            id=order_id,
            tenant_id=tenant_id,
            external_id=f"analytics-order-{order_index}",
            customer_id=None,
            status="paid",
            currency="ETB",
            subtotal=subtotal,
            discount_total=Decimal("0.00"),
            tax_total=Decimal("0.00"),
            shipping_total=Decimal("0.00"),
            grand_total=subtotal,
            ordered_at=(
                base_time
                - timedelta(minutes=order_index)
            ),
            paid_at=base_time,
            cancelled_at=None,
        )

        orders.append(order)

        for line_index, product in enumerate(
            selected_products
        ):
            order_items.append(
                OrderItem(
                    id=uuid5(
                        config.namespace,
                        (
                            f"analytics-order-item-"
                            f"{order_index}-{line_index}"
                        ),
                    ),
                    tenant_id=tenant_id,
                    order_id=order_id,
                    product_id=product.id,
                    external_product_id=product.external_id,
                    product_title=product.title,
                    sku=None,
                    quantity=quantity,
                    unit_price=unit_price,
                    discount_total=Decimal("0.00"),
                    refunded_quantity=0,
                )
            )

    session.add_all(orders)
    session.flush()

    session.add_all(order_items)
    session.flush()

    report["fixture"] = {
        "tenant_id": str(tenant_id),
        "products": len(products),
        "events": len(events),
        "orders": len(orders),
        "order_items": len(order_items),
        "order_catalog_start": config.order_catalog_start,
        "order_catalog_size": config.order_catalog_size,
        "target_product_id": str(products[0].id),
        "target_event_count": config.target_event_count,
        "other_product_event_count": (
            config.event_count - config.target_event_count
        ),
    }

    return tenant_id, products


def capture_query_plans(
    session,
    captured_sql,
    report,
):
    for query_name in ("trending", "fbt"):
        if query_name not in captured_sql:
            raise RuntimeError(
                f"Could not capture SQL for {query_name}."
            )

        statement, parameters = captured_sql[query_name]

        try:
            # Savepoint prevents a failed EXPLAIN from leaving
            # the entire fixture transaction in an aborted state.
            with session.begin_nested():
                plan = session.connection().exec_driver_sql(
                    "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) "
                    + statement,
                    parameters,
                ).scalar_one()

            report["query_plans"][query_name] = plan

            print(
                f"\n========== {query_name.upper()} QUERY PLAN =========="
            )
            print(
                json.dumps(
                    plan,
                    indent=2,
                    default=str,
                )
            )

        except Exception as exc:
            report["query_plans"][query_name] = {
                "error": str(exc),
            }

            print(
                f"EXPLAIN failed for {query_name}: {exc}"
            )


def main():
    url = build_database_url()

    engine = create_engine(
        url,
        pool_pre_ping=True,
        hide_parameters=True,
    )

    report = {
        "benchmark": "bamo_analytics_query_performance",
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "database": DATABASE_NAME,
        "database_role": url.username,
        "workload": {
            "products": PRODUCT_COUNT,
            "events": EVENT_COUNT,
            "orders": ORDER_COUNT,
            "target_events": TARGET_EVENT_COUNT,
            "warmups": WARMUP_RUNS,
            "measured_runs": MEASURED_RUNS,
        },
        "results": [],
        "query_plans": {},
        "rollback_verified": False,
    }

    captured_sql = {}

    @event.listens_for(
        engine,
        "before_cursor_execute",
    )
    def capture_queries(
        conn,
        cursor,
        statement,
        parameters,
        context,
        executemany,
    ):
        normalized = statement.lower()

        if (
            "select" in normalized
            and "events" in normalized
            and "products" in normalized
            and "orders" not in normalized
        ):
            captured_sql["trending"] = (
                statement,
                parameters,
            )

        if (
            "select" in normalized
            and "orders" in normalized
            and "order_items" in normalized
            and "products" in normalized
        ):
            captured_sql["fbt"] = (
                statement,
                parameters,
            )

    try:
        with Session(engine) as session:
            # Initial read-only checks.
            original_counts = get_counts(session)

            print(
                "========== ORIGINAL DATABASE COUNTS =========="
            )

            for table, count in original_counts.items():
                print(f"{table}: {count}")

            if original_counts != BASELINE_COUNTS:
                raise RuntimeError(
                    "Unexpected original fixture counts. "
                    "Refusing benchmark."
                )

            # get_counts() triggered SQLAlchemy autobegin.
            # End that read transaction before starting the fixture.
            session.rollback()

            # Manually manage the fixture transaction so rollback
            # is guaranteed even if a benchmark assertion fails.
            fixture_transaction = session.begin()

            benchmark_error = None

            try:
                verify_identity(session)
                tenant_id, products = seed_fixture(
                    session,
                    report,
                )

                trending_since = (
                    datetime.now(timezone.utc)
                    - timedelta(days=7)
                )

                trending_function = lambda: (
                    get_trending_products(
                        session,
                        tenant_id,
                        trending_since,
                        limit=TRENDING_LIMIT,
                    )
                )

                fbt_function = lambda: (
                    get_frequently_bought_together(
                        session,
                        tenant_id,
                        products[0].id,
                        limit=FBT_LIMIT,
                        min_support=FBT_MIN_SUPPORT,
                    )
                )

                print(
                    "\n========== RUNNING TRENDING =========="
                )

                trending_result = benchmark_query(
                    "trending",
                    trending_function,
                )

                print(trending_result)

                print(
                    "\n========== RUNNING FBT =========="
                )

                fbt_result = benchmark_query(
                    "frequently_bought_together",
                    fbt_function,
                )

                print(fbt_result)

                report["results"] = [
                    trending_result,
                    fbt_result,
                ]

                # Correctness checks for the controlled workload.
                trending_products = {
                    product.id
                    for product, score in trending_function()
                }

                if not trending_products:
                    raise RuntimeError(
                        "Trending returned no products."
                    )

                if products[0].id not in trending_products:
                    raise RuntimeError(
                        "Seeded high-score target product "
                        "missing from trending results."
                    )

                fbt_results = fbt_function()

                if not fbt_results:
                    raise RuntimeError(
                        "FBT returned no companion products."
                    )

                if any(
                    product.id == products[0].id
                    for product, support in fbt_results
                ):
                    raise RuntimeError(
                        "FBT returned the target product itself."
                    )

                if any(
                    support < FBT_MIN_SUPPORT
                    for product, support in fbt_results
                ):
                    raise RuntimeError(
                        "FBT returned support below threshold."
                    )

                report["correctness"] = {
                    "trending_nonempty": True,
                    "trending_target_present": True,
                    "fbt_nonempty": True,
                    "fbt_excludes_target": True,
                    "fbt_support_valid": True,
                }

                capture_query_plans(
                    session,
                    captured_sql,
                    report,
                )

                print(
                    "\nBenchmark fixture transaction "
                    "will be rolled back."
                )

            except Exception as exc:
                benchmark_error = exc

            finally:
                if fixture_transaction.is_active:
                    fixture_transaction.rollback()

            # Verify the fixture was not permanently changed.
            after_counts = get_counts(session)

            print(
                "\n========== COUNTS AFTER ROLLBACK =========="
            )

            for table, count in after_counts.items():
                print(f"{table}: {count}")

            if after_counts != original_counts:
                raise RuntimeError(
                    "Rollback verification failed. "
                    f"Before={original_counts}, "
                    f"after={after_counts}"
                )

            report["rollback_verified"] = True

            if benchmark_error is not None:
                report["benchmark_error"] = (
                    repr(benchmark_error)
                )

                raise benchmark_error

        results_dir = (
            ROOT
            / "benchmarks"
            / "results"
        )

        results_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        timestamp = datetime.now(
            timezone.utc
        ).strftime("%Y%m%dT%H%M%SZ")

        report_path = (
            results_dir
            / f"bamo_analytics_queries_{timestamp}.json"
        )

        report_path.write_text(
            json.dumps(
                report,
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )

        print(
            "\n========== BENCHMARK COMPLETE =========="
        )
        print(
            "Rollback verified:",
            report["rollback_verified"],
        )
        print(
            "Report:",
            report_path,
        )

    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
