import json
import statistics
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from uuid import UUID, uuid5

from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import Session

import benchmark_analytics_queries as baseline
import benchmark_analytics_sql_three_strategy_quick as candidates

from bamo.database.models import Product
from bamo.database.models.order import Order
from bamo.database.models.order_item import OrderItem
from bamo.database.models.tenant import Tenant
from bamo.recommendation.analytics.repository import (
    get_frequently_bought_together,
)


ROOT = Path(r"C:\yebuna-recommender")
RESULTS_DIR = ROOT / "benchmarks" / "results"

NAMESPACE = UUID(
    "7a31d9e2-5c84-4b16-9f20-3d6e8a1c5274"
)
TENANT_SLUG = "bamo-fbt-scale-20261223"

PRODUCT_COUNT = 5000
ORDER_COUNT = 10000
COMPANION_POOL_SIZE = 1200

WARMUP_PAIRS = 1
MEASURED_PAIRS = 7

FBT_LIMIT = 50
FBT_MIN_SUPPORT = 2

UNIT_PRICE = Decimal("10.00")

ELIGIBLE_STATUSES = {
    "paid",
    "fulfilled",
    "partially_refunded",
}

ORDER_STATUSES = (
    "paid",
    "fulfilled",
    "partially_refunded",
    "pending",
    "cancelled",
    "refunded",
)

STRATEGY_SQL = {
    "aggregate": candidates.FBT_AGGREGATE_SQL,
    "materialized": candidates.FBT_MATERIALIZED_SQL,
    "direct": candidates.FBT_DIRECT_SQL,
    "active_products": candidates.FBT_ACTIVE_PRODUCTS_SQL,
    "support_first": candidates.FBT_SUPPORT_FIRST_SQL,
    "lateral": candidates.FBT_LATERAL_SQL,
}


def deterministic_id(name):
    return uuid5(NAMESPACE, name)


def normalize_result(rows):
    return [
        (str(product.id), int(score))
        for product, score in rows
    ]


def create_products(session, tenant_id):
    products = []

    for index in range(PRODUCT_COUNT):
        products.append(
            Product(
                id=deterministic_id(
                    f"distributed-product-{index}"
                ),
                tenant_id=tenant_id,
                external_id=f"distributed-product-{index}",
                title=f"Distributed FBT Product {index}",
                description=(
                    "Synthetic product for distributed "
                    "frequently-bought-together benchmarking."
                ),
                category=f"Category-{index % 40}",
                subcategory=f"Subcategory-{index % 15}",
                price=UNIT_PRICE,
                currency="ETB",
                stock=50,
                is_active=(index % 97 != 0),
            )
        )

    # The target must remain active.
    products[0].is_active = True

    session.add_all(products)
    session.flush()

    return products


def companion_indices(order_index):
    selected = []

    # Three companions from a broad pool.
    # The modular pattern gives products recurring support
    # without concentrating almost all orders on a tiny set.
    for slot in range(3):
        offset = (
            order_index * (17 + slot * 6)
            + (order_index // 11) * (slot + 3) * 7
            + slot * 29
        ) % COMPANION_POOL_SIZE

        selected.append(1 + offset)

    # Occasionally add a fourth companion.
    if order_index % 4 == 0:
        offset = (
            order_index * 31
            + order_index // 9
            + 83
        ) % COMPANION_POOL_SIZE
        selected.append(1 + offset)

    return selected


def seed_distributed_fixture(session):
    tenant_id = deterministic_id("distributed-tenant")

    tenant = Tenant(
        id=tenant_id,
        name="BAMO Distributed FBT Pilot",
        slug=TENANT_SLUG,
        is_active=True,
        max_products=PRODUCT_COUNT + 100,
    )

    session.add(tenant)
    session.flush()

    products = create_products(session, tenant_id)

    base_time = datetime.now(timezone.utc)

    orders = []
    order_items = []

    target = products[0]

    for order_index in range(ORDER_COUNT):
        order_id = deterministic_id(
            f"distributed-order-{order_index}"
        )

        status = ORDER_STATUSES[
            order_index % len(ORDER_STATUSES)
        ]

        # The target appears in four out of every five orders.
        contains_target = order_index % 5 != 0

        selected_indices = []

        if contains_target:
            selected_indices.append(0)

        selected_indices.extend(
            companion_indices(order_index)
        )

        # Keep intentional duplicate product lines in a subset
        # of orders. The SQL should count support by distinct order.
        if order_index % 17 == 0:
            selected_indices.append(
                selected_indices[-1]
            )

        # Do not deduplicate: duplicate lines are intentional.
        # Keep the order subtotal consistent with each OrderItem quantity.
        subtotal = UNIT_PRICE * sum(
            2 if (order_index + line_index) % 3 == 0 else 1
            for line_index, _ in enumerate(selected_indices)
        )

        ordered_at = (
            base_time - timedelta(minutes=order_index)
        )

        paid_at = (
            ordered_at
            if status in ELIGIBLE_STATUSES
            or status == "refunded"
            else None
        )

        cancelled_at = (
            ordered_at
            if status == "cancelled"
            else None
        )

        order = Order(
            id=order_id,
            tenant_id=tenant_id,
            external_id=f"distributed-order-{order_index}",
            customer_id=None,
            status=status,
            currency="ETB",
            subtotal=subtotal,
            discount_total=Decimal("0.00"),
            tax_total=Decimal("0.00"),
            shipping_total=Decimal("0.00"),
            grand_total=subtotal,
            ordered_at=ordered_at,
            paid_at=paid_at,
            cancelled_at=cancelled_at,
        )

        orders.append(order)

        for line_index, product_index in enumerate(
            selected_indices
        ):
            product = products[product_index]

            quantity = (
                2 if (order_index + line_index) % 3 == 0
                else 1
            )

            refunded_quantity = 0

            # Refund examples apply to companion lines only.
            # The target line is always retained for eligible
            # target orders so the target-order population remains
            # measurable.
            if product_index != 0:
                if (order_index + line_index) % 19 == 0:
                    refunded_quantity = quantity
                elif (
                    quantity == 2
                    and (order_index + line_index) % 7 == 0
                ):
                    refunded_quantity = 1

            order_items.append(
                OrderItem(
                    id=deterministic_id(
                        (
                            f"distributed-item-"
                            f"{order_index}-{line_index}"
                        )
                    ),
                    tenant_id=tenant_id,
                    order_id=order_id,
                    product_id=product.id,
                    external_product_id=product.external_id,
                    product_title=product.title,
                    sku=None,
                    quantity=quantity,
                    unit_price=UNIT_PRICE,
                    discount_total=Decimal("0.00"),
                    refunded_quantity=refunded_quantity,
                )
            )

    session.add_all(orders)
    session.flush()

    session.add_all(order_items)
    session.flush()

    eligible_target_orders = sum(
        1
        for index in range(ORDER_COUNT)
        if index % 5 != 0
        and ORDER_STATUSES[index % len(ORDER_STATUSES)]
        in ELIGIBLE_STATUSES
    )

    return {
        "tenant_id": tenant_id,
        "products": products,
        "target_id": target.id,
        "order_items_count": len(order_items),
        "eligible_target_orders": eligible_target_orders,
    }


def orm_query(session, sql, params):
    return (
        session.query(
            Product,
            text("score"),
        )
        .from_statement(text(sql))
        .params(**params)
        .all()
    )


def build_strategies(session, tenant_id, target_id):
    params = {
        "tenant_id": tenant_id,
        "product_id": target_id,
        "limit": FBT_LIMIT,
        "min_support": FBT_MIN_SUPPORT,
    }

    functions = {
        "current": lambda: get_frequently_bought_together(
            session,
            tenant_id,
            target_id,
            limit=FBT_LIMIT,
            min_support=FBT_MIN_SUPPORT,
        )
    }

    for name, sql in STRATEGY_SQL.items():
        functions[name] = (
            lambda sql=sql: orm_query(
                session,
                sql,
                params,
            )
        )

    return functions


def verify_exact_results(functions):
    print(
        "\n========== DISTRIBUTED FBT EXACT RESULT CHECK =========="
    )

    expected = normalize_result(functions["current"]())

    if not expected:
        raise RuntimeError(
            "Repository FBT returned no rows. "
            "Refusing to benchmark an empty result."
        )

    print(
        "Repository result count:",
        len(expected),
    )

    for name, function in functions.items():
        if name == "current":
            continue

        actual = normalize_result(function())

        if actual != expected:
            raise RuntimeError(
                f"Exact result mismatch: {name}. "
                "Timing is cancelled."
            )

        print(
            f"{name} exact result match: PASS "
            f"({len(actual)} rows)"
        )

    return expected


def paired_benchmark(functions):
    labels = list(functions)
    candidates_only = [
        label for label in labels
        if label != "current"
    ]

    samples = {
        label: []
        for label in labels
    }

    paired_ratios = {
        label: []
        for label in candidates_only
    }

    print(
        "\n========== DISTRIBUTED FBT WARM-UP =========="
    )

    for label in labels:
        result = functions[label]()

        if not result:
            raise RuntimeError(
                f"{label} returned no rows during warm-up."
            )

    print(
        "\n========== DISTRIBUTED FBT MEASURED PAIRS =========="
    )

    for pair_index in range(MEASURED_PAIRS):
        rotation = pair_index % len(labels)
        execution_order = (
            labels[rotation:] + labels[:rotation]
        )

        elapsed = {}

        print(
            f"\nMeasured pair {pair_index + 1}/"
            f"{MEASURED_PAIRS}: {execution_order}"
        )

        for label in execution_order:
            started = time.perf_counter()
            result = functions[label]()
            elapsed_ms = (
                time.perf_counter() - started
            ) * 1000

            if not result:
                raise RuntimeError(
                    f"{label} returned no rows during timing."
                )

            samples[label].append(elapsed_ms)
            elapsed[label] = elapsed_ms

            print(
                f"  {label}: {elapsed_ms:.3f} ms"
            )

        for candidate in candidates_only:
            paired_ratios[candidate].append(
                elapsed["current"] / elapsed[candidate]
            )

    def summarize(values):
        return {
            "median_ms": round(
                statistics.median(values), 3
            ),
            "min_ms": round(min(values), 3),
            "max_ms": round(max(values), 3),
            "samples_ms": [
                round(value, 3)
                for value in values
            ],
        }

    return {
        "warmup_pairs": WARMUP_PAIRS,
        "measured_pairs": MEASURED_PAIRS,
        "execution_order": (
            "seven strategies; rotating start order"
        ),
        "strategies": {
            label: summarize(values)
            for label, values in samples.items()
        },
        "median_paired_speedup": {
            label: round(
                statistics.median(values), 3
            )
            for label, values in paired_ratios.items()
        },
        "paired_speedup_samples": {
            label: [
                round(value, 3)
                for value in values
            ]
            for label, values in paired_ratios.items()
        },
    }


def capture_repository_plan(session, captured):
    if "sql" not in captured:
        raise RuntimeError(
            "Repository SQL was not captured. Refusing to explain "
            "an approximation."
        )

    sql = captured["sql"]
    parameters = captured["parameters"]

    explain_sql = (
        "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) "
        + sql
    )

    return session.connection().exec_driver_sql(
        explain_sql,
        parameters,
    ).scalar_one()


def capture_lateral_plan(session, tenant_id, target_id):
    parameters = {
        "tenant_id": tenant_id,
        "product_id": target_id,
        "limit": FBT_LIMIT,
        "min_support": FBT_MIN_SUPPORT,
    }

    explain_sql = (
        "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) "
        + candidates.FBT_LATERAL_SQL
    )

    return session.execute(
        text(explain_sql),
        parameters,
    ).scalar_one()


def verify_lab_identity(session):
    identity = session.execute(
        text(
            """
            SELECT current_database(),
                   current_user,
                   current_setting('transaction_read_only')
            """
        )
    ).one()

    expected = ("bamo_fbt_scale_lab", "bamo_migrator", "off")

    print("========== LAB DATABASE IDENTITY ==========")
    print(identity)

    if identity != expected:
        raise RuntimeError(
            f"Unexpected lab database identity: {identity}"
        )


def main():
    url = baseline.build_database_url().set(
        database="bamo_fbt_scale_lab"
    )

    if url.username != "bamo_migrator" or url.database != "bamo_fbt_scale_lab":
        raise RuntimeError(
            "Unexpected database identity in connection URL."
        )

    engine = create_engine(
        url,
        pool_pre_ping=True,
        hide_parameters=True,
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%SZ")

    report = {
        "benchmark": "bamo_analytics_fbt_scale_experiment",
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "database": "bamo_fbt_scale_lab",
        "database_role": url.username,
        "workload": {
            "products": PRODUCT_COUNT,
            "orders": ORDER_COUNT,
            "companion_pool_size": COMPANION_POOL_SIZE,
            "target_products_timed": 1,
            "warmup_pairs": WARMUP_PAIRS,
            "measured_pairs": MEASURED_PAIRS,
            "fbt_limit": FBT_LIMIT,
            "fbt_min_support": FBT_MIN_SUPPORT,
        },
        "fixture": {},
        "correctness": {},
        "results": {},
        "query_plans": {},
        "fixture_committed_verified": False,
        "analyze_completed": False,
    }

    try:
        with Session(engine) as session:
            original_counts = baseline.get_counts(session)

            print(
                "\n========== ORIGINAL DATABASE COUNTS =========="
            )
            print(original_counts)

            if original_counts != baseline.BASELINE_COUNTS:
                raise RuntimeError(
                    "Baseline database counts mismatch. "
                    "Refusing to benchmark."
                )

            session.rollback()

            transaction = session.begin()

            try:
                verify_lab_identity(session)

                fixture = seed_distributed_fixture(session)

                # Commit the synthetic fixture so ANALYZE can
                # collect statistics from visible, committed rows.
                transaction.commit()

                print(
                    "\n========== SYNTHETIC FIXTURE COMMITTED =========="
                )

                with session.begin():
                    for table_name in (
                        "orders",
                        "order_items",
                        "products",
                    ):
                        session.execute(
                            text(f"ANALYZE public.{table_name}")
                        )
                        print(f"ANALYZE completed: {table_name}")

                report["analyze_completed"] = True


                tenant_id = fixture["tenant_id"]
                target_id = fixture["target_id"]

                report["fixture"] = {
                    "tenant_id": str(tenant_id),
                    "tenant_slug": TENANT_SLUG,
                    "namespace": str(NAMESPACE),
                    "products": PRODUCT_COUNT,
                    "orders": ORDER_COUNT,
                    "order_items": fixture["order_items_count"],
                    "events": 0,
                    "eligible_target_orders": (
                        fixture["eligible_target_orders"]
                    ),
                    "target_product_id": str(target_id),
                    "companion_pool_size": COMPANION_POOL_SIZE,
                    "status_mix": {
                        status: ORDER_COUNT // len(ORDER_STATUSES)
                        for status in ORDER_STATUSES
                    },
                    "duplicate_lines": True,
                    "partial_and_full_refunds": True,
                    "inactive_companion_products": True,
                }

                print(
                    "\n========== DISTRIBUTED FIXTURE =========="
                )
                print(
                    json.dumps(
                        report["fixture"],
                        indent=2,
                    )
                )

                functions = build_strategies(
                    session,
                    tenant_id,
                    target_id,
                )

                captured_repository = {}

                def capture_current_repository_sql(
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
                        and "orders" in normalized
                        and "order_items" in normalized
                        and "products" in normalized
                    ):
                        captured_repository["sql"] = statement
                        captured_repository["parameters"] = parameters

                event.listen(
                    engine,
                    "before_cursor_execute",
                    capture_current_repository_sql,
                )

                try:
                    functions["current"]()
                finally:
                    event.remove(
                        engine,
                        "before_cursor_execute",
                        capture_current_repository_sql,
                    )

                if "sql" not in captured_repository:
                    raise RuntimeError(
                        "Could not capture the repository FBT SQL."
                    )

                print(
                    "Captured exact repository FBT SQL and DBAPI parameters."
                )

                expected = verify_exact_results(functions)

                report["correctness"] = {
                    "repository_non_empty": True,
                    "candidate_exact_matches": {
                        name: True
                        for name in STRATEGY_SQL
                    },
                    "result_count": len(expected),
                }

                report["results"]["fbt"] = paired_benchmark(
                    functions
                )

                print(
                    "\n========== DISTRIBUTED FBT RESULTS =========="
                )
                print(
                    json.dumps(
                        report["results"]["fbt"],
                        indent=2,
                    )
                )

                print(
                    "\n========== CAPTURE FBT QUERY PLANS =========="
                )

                with session.begin_nested():
                    report["query_plans"]["repository_current"] = (
                        capture_repository_plan(
                            session,
                            captured_repository,
                        )
                    )

                print("Repository current query plan captured.")

                with session.begin_nested():
                    report["query_plans"]["lateral_candidate"] = (
                        capture_lateral_plan(
                            session,
                            tenant_id,
                            target_id,
                        )
                    )

                print("Lateral candidate query plan captured.")

            finally:
                if transaction.is_active:
                    transaction.rollback()

            session.rollback()
            after_counts = baseline.get_counts(session)

            expected_counts = dict(original_counts)
            expected_counts["tenants"] += 1
            expected_counts["products"] += PRODUCT_COUNT
            expected_counts["orders"] += ORDER_COUNT
            expected_counts["order_items"] += (
                fixture["order_items_count"]
            )

            print(
                "\\n========== COUNTS AFTER FIXTURE COMMIT =========="
            )
            print(after_counts)

            print(
                "\\n========== EXPECTED COUNTS =========="
            )
            print(expected_counts)

            if after_counts != expected_counts:
                raise RuntimeError(
                    "Committed fixture count verification failed. "
                    f"Expected={expected_counts}, "
                    f"actual={after_counts}"
                )

            report["fixture_committed_verified"] = True
            report["database_counts_before"] = original_counts
            report["database_counts_after"] = after_counts

        RESULTS_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        report_path = (
            RESULTS_DIR
            / f"bamo_analytics_fbt_analyze_experiment_{timestamp}.json"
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
            "\n========== DISTRIBUTED FBT PILOT COMPLETE =========="
        )
        print("Fixture committed and verified:", report["fixture_committed_verified"])
        print("ANALYZE completed:", report["analyze_completed"])
        print("Report:", report_path)

    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
