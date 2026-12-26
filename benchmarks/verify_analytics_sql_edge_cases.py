from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from uuid import UUID, uuid5

from sqlalchemy import text
from sqlalchemy.orm import Session

import benchmark_analytics_queries as baseline
import benchmark_analytics_sql_three_strategy_quick as candidates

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
NAMESPACE = UUID("5f8e9c21-7b43-4e61-9a20-6d3f1b8c2047")

SINCE = datetime(2026, 1, 1, tzinfo=timezone.utc)
NOW = datetime(2026, 1, 15, tzinfo=timezone.utc)

TRENDING_LIMIT = 50
FBT_LIMIT = 50
FBT_MIN_SUPPORT = 2

EVENT_WEIGHTS = {
    "view": 1,
    "click": 2,
    "like": 3,
    "add_to_cart": 4,
    "purchase": 5,
}

ELIGIBLE_STATUSES = {
    "paid",
    "fulfilled",
    "partially_refunded",
}


def uid(label):
    return uuid5(NAMESPACE, label)


def make_product(session, tenant, label, *, active=True):
    product = Product(
        id=uid(f"product:{label}"),
        tenant_id=tenant.id,
        external_id=f"edge-{label}",
        title=f"Edge Case Product {label}",
        description="Deterministic SQL correctness fixture.",
        category="Benchmark",
        subcategory="Edge cases",
        price=Decimal("100.00"),
        currency="ETB",
        stock=10,
        is_active=active,
    )
    session.add(product)
    session.flush()
    return product


def make_event(session, tenant, product, event_type, occurred_at, label):
    session.add(
        Event(
            id=uid(f"event:{label}"),
            tenant_id=tenant.id,
            customer_id=None,
            product_id=product.id,
            event_type=event_type,
            session_id=f"edge-session-{label}",
            event_metadata={"fixture": "analytics_sql_edge_cases"},
            occurred_at=occurred_at,
        )
    )


def make_order(session, tenant, label, items, *, status="paid"):
    """
    items: iterable of (Product, quantity, refunded_quantity).
    Duplicate product lines are deliberately permitted.
    """
    unit_price = Decimal("10.00")
    subtotal = sum(
        unit_price * quantity
        for _, quantity, _ in items
    )

    order = Order(
        id=uid(f"order:{label}"),
        tenant_id=tenant.id,
        external_id=f"edge-order-{label}",
        customer_id=None,
        status=status,
        currency="ETB",
        subtotal=subtotal,
        discount_total=Decimal("0.00"),
        tax_total=Decimal("0.00"),
        shipping_total=Decimal("0.00"),
        grand_total=subtotal,
        ordered_at=NOW,
        paid_at=None if status == "pending" else NOW,
        cancelled_at=NOW if status == "cancelled" else None,
    )
    session.add(order)
    session.flush()

    for index, (product, quantity, refunded_quantity) in enumerate(items):
        session.add(
            OrderItem(
                id=uid(f"order-item:{label}:{index}"),
                tenant_id=tenant.id,
                order_id=order.id,
                product_id=product.id,
                external_product_id=product.external_id,
                product_title=product.title,
                sku=None,
                quantity=quantity,
                unit_price=unit_price,
                discount_total=Decimal("0.00"),
                refunded_quantity=refunded_quantity,
            )
        )

    session.flush()
    return order


def normalize(rows):
    return [
        (str(product.id), int(score))
        for product, score in rows
    ]


def orm_query(session, sql, params):
    return (
        session.query(Product, text("score"))
        .from_statement(text(sql))
        .params(**params)
        .all()
    )


def assert_equal(label, actual, expected):
    if actual != expected:
        print(f"\n{label}: FAIL")
        print("Expected:", expected)
        print("Actual:  ", actual)
        raise AssertionError(f"{label} did not match expected results.")

    print(f"{label}: PASS ({len(actual)} rows)")


def create_fixture(session):
    tenant = Tenant(
        id=uid("tenant:primary"),
        name="Analytics SQL Edge Case Tenant",
        slug="bamo-analytics-sql-edge-cases",
        is_active=True,
        max_products=100,
    )

    other_tenant = Tenant(
        id=uid("tenant:other"),
        name="Analytics SQL Other Tenant",
        slug="bamo-analytics-sql-edge-cases-other",
        is_active=True,
        max_products=100,
    )

    session.add_all([tenant, other_tenant])
    session.flush()

    # Trending products.
    trend_a = make_product(session, tenant, "trend-a")
    trend_b = make_product(session, tenant, "trend-b")
    trend_tie_1 = make_product(session, tenant, "trend-tie-1")
    trend_tie_2 = make_product(session, tenant, "trend-tie-2")
    trend_inactive = make_product(
        session,
        tenant,
        "trend-inactive",
        active=False,
    )

    other_trend = make_product(
        session,
        other_tenant,
        "other-tenant-trend",
    )

    # A: view + click + purchase = 8.
    make_event(session, tenant, trend_a, "view", SINCE, "trend-a-view")
    make_event(
        session,
        tenant,
        trend_a,
        "click",
        SINCE + timedelta(hours=1),
        "trend-a-click",
    )
    make_event(
        session,
        tenant,
        trend_a,
        "purchase",
        NOW + timedelta(days=1),
        "trend-a-future-purchase",
    )

    # This older event must not add another point to A's score.
    make_event(
        session,
        tenant,
        trend_a,
        "view",
        SINCE - timedelta(seconds=1),
        "trend-a-before-since",
    )

    # B: like + add_to_cart = 7.
    make_event(session, tenant, trend_b, "like", SINCE, "trend-b-like")
    make_event(
        session,
        tenant,
        trend_b,
        "add_to_cart",
        SINCE + timedelta(hours=2),
        "trend-b-cart",
    )

    # Equal scores test deterministic UUID ordering.
    make_event(
        session,
        tenant,
        trend_tie_1,
        "view",
        SINCE,
        "trend-tie-1-view",
    )
    make_event(
        session,
        tenant,
        trend_tie_2,
        "view",
        SINCE,
        "trend-tie-2-view",
    )

    # Inactive product has a larger score but must not appear.
    for index, event_type in enumerate(
        ("purchase", "purchase", "purchase")
    ):
        make_event(
            session,
            tenant,
            trend_inactive,
            event_type,
            SINCE,
            f"trend-inactive-{index}",
        )

    # Other tenant's event must not leak into the primary tenant.
    make_event(
        session,
        other_tenant,
        other_trend,
        "purchase",
        SINCE,
        "other-tenant-event",
    )

    # FBT products.
    target = make_product(session, tenant, "fbt-target")
    companion_a = make_product(session, tenant, "fbt-companion-a")
    companion_b = make_product(session, tenant, "fbt-companion-b")
    companion_c = make_product(session, tenant, "fbt-companion-c")

    fully_refunded_companion = make_product(
        session,
        tenant,
        "fbt-fully-refunded-companion",
    )
    inactive_companion = make_product(
        session,
        tenant,
        "fbt-inactive-companion",
        active=False,
    )

    inactive_target = make_product(
        session,
        tenant,
        "fbt-inactive-target",
        active=False,
    )

    other_target = make_product(
        session,
        other_tenant,
        "other-tenant-fbt-target",
    )
    other_companion = make_product(
        session,
        other_tenant,
        "other-tenant-fbt-companion",
    )

    # Eligible order 1:
    # A appears on duplicate lines but counts as one supporting order.
    # B and C each receive one supporting order.
    # Fully refunded companion contributes no support.
    make_order(
        session,
        tenant,
        "eligible-paid-1",
        [
            (target, 1, 0),
            (companion_a, 1, 0),
            (companion_a, 2, 0),
            (companion_b, 1, 0),
            (companion_c, 1, 0),
            (fully_refunded_companion, 1, 1),
            (inactive_companion, 1, 0),
            (target, 1, 0),
        ],
        status="paid",
    )

    # Eligible order 2:
    # A has a partially refunded line with remaining quantity.
    # B and C each receive their second supporting order.
    make_order(
        session,
        tenant,
        "eligible-fulfilled-2",
        [
            (target, 1, 0),
            (companion_a, 2, 1),
            (companion_b, 1, 0),
            (companion_c, 1, 0),
            (inactive_companion, 1, 0),
        ],
        status="fulfilled",
    )

    # Eligible order 3:
    # A receives its third supporting order.
    make_order(
        session,
        tenant,
        "eligible-partially-refunded-3",
        [
            (target, 1, 0),
            (companion_a, 1, 0),
        ],
        status="partially_refunded",
    )

    # A fully refunded target line excludes this entire order.
    make_order(
        session,
        tenant,
        "fully-refunded-target",
        [
            (target, 1, 1),
            (companion_a, 1, 0),
        ],
        status="paid",
    )

    # Ineligible order statuses must not contribute.
    for status in ("pending", "cancelled", "refunded"):
        make_order(
            session,
            tenant,
            f"ineligible-{status}",
            [
                (target, 1, 0),
                (companion_a, 1, 0),
                (companion_b, 1, 0),
                (companion_c, 1, 0),
            ],
            status=status,
        )

    # An order for an inactive target should not produce recommendations.
    make_order(
        session,
        tenant,
        "inactive-target-order",
        [
            (inactive_target, 1, 0),
            (companion_a, 1, 0),
        ],
        status="paid",
    )

    # Separate tenant's order must not contribute to primary tenant.
    make_order(
        session,
        other_tenant,
        "other-tenant-order",
        [
            (other_target, 1, 0),
            (other_companion, 1, 0),
        ],
        status="paid",
    )

    session.flush()

    return {
        "tenant": tenant,
        "other_tenant": other_tenant,
        "trending": {
            "a": trend_a,
            "b": trend_b,
            "tie_1": trend_tie_1,
            "tie_2": trend_tie_2,
            "inactive": trend_inactive,
        },
        "fbt": {
            "target": target,
            "inactive_target": inactive_target,
            "a": companion_a,
            "b": companion_b,
            "c": companion_c,
        },
    }


def verify_trending(session, fixture):
    tenant_id = fixture["tenant"].id
    products = fixture["trending"]

    params = {
        "tenant_id": tenant_id,
        "since": SINCE,
        "limit": TRENDING_LIMIT,
    }

    expected = [
        (str(products["a"].id), 8),
        (str(products["b"].id), 7),
    ]

    tie_rows = [
        (str(products["tie_1"].id), 1),
        (str(products["tie_2"].id), 1),
    ]
    expected.extend(sorted(tie_rows, key=lambda row: row[0]))

    current = normalize(
        get_trending_products(
            session,
            tenant_id,
            SINCE,
            limit=TRENDING_LIMIT,
        )
    )

    assert_equal("Trending repository vs hand-calculated result", current, expected)

    candidate_functions = {
        "aggregate": candidates.TRENDING_AGGREGATE_SQL,
        "materialized": candidates.TRENDING_MATERIALIZED_SQL,
    }

    for name, sql in candidate_functions.items():
        actual = normalize(orm_query(session, sql, params))
        assert_equal(f"Trending {name} vs expected", actual, expected)
        assert_equal(f"Trending {name} vs repository", actual, current)

    # Force LIMIT truncation and verify the selected top two rows.
    top_k_params = {**params, "limit": 2}
    top_k_expected = expected[:2]

    top_k_current = normalize(
        get_trending_products(
            session,
            tenant_id,
            SINCE,
            limit=2,
        )
    )
    assert_equal(
        "Trending repository top-k",
        top_k_current,
        top_k_expected,
    )

    for name, sql in candidate_functions.items():
        actual = normalize(orm_query(session, sql, top_k_params))
        assert_equal(
            f"Trending {name} top-k",
            actual,
            top_k_expected,
        )

    print("Trending top-k truncation: PASS")

    print("Trending edge cases covered:")
    print("- All five event weights are represented across the fixture.")
    print("- Event exactly at since is included.")
    print("- Event before since is excluded.")
    print("- Future event is included, matching repository semantics.")
    print("- Inactive products and other-tenant events are excluded.")
    print("- Equal-score results use ascending product UUID.")


def verify_fbt(session, fixture):
    tenant_id = fixture["tenant"].id
    products = fixture["fbt"]
    target_id = products["target"].id

    params = {
        "tenant_id": tenant_id,
        "product_id": target_id,
        "limit": FBT_LIMIT,
        "min_support": FBT_MIN_SUPPORT,
    }

    expected_support = [
        (str(products["a"].id), 3),
        (str(products["b"].id), 2),
        (str(products["c"].id), 2),
    ]

    # B and C tie at support 2; UUID is the secondary sort key.
    expected_support = sorted(
        expected_support,
        key=lambda row: (-row[1], row[0]),
    )

    current = normalize(
        get_frequently_bought_together(
            session,
            tenant_id,
            target_id,
            limit=FBT_LIMIT,
            min_support=FBT_MIN_SUPPORT,
        )
    )

    assert_equal(
        "FBT repository vs hand-calculated result",
        current,
        expected_support,
    )

    candidate_functions = {
        "aggregate": candidates.FBT_AGGREGATE_SQL,
        "materialized": candidates.FBT_MATERIALIZED_SQL,
        "direct": candidates.FBT_DIRECT_SQL,
        "active_products": candidates.FBT_ACTIVE_PRODUCTS_SQL,
        "support_first": candidates.FBT_SUPPORT_FIRST_SQL,
        "lateral": candidates.FBT_LATERAL_SQL,
    }

    for name, sql in candidate_functions.items():
        actual = normalize(orm_query(session, sql, params))
        assert_equal(f"FBT {name} vs expected", actual, expected_support)
        assert_equal(f"FBT {name} vs repository", actual, current)

    # Force LIMIT truncation at a tied support score.
    top_k_params = {**params, "limit": 2}
    top_k_expected = expected_support[:2]

    top_k_current = normalize(
        get_frequently_bought_together(
            session,
            tenant_id,
            target_id,
            limit=2,
            min_support=FBT_MIN_SUPPORT,
        )
    )
    assert_equal(
        "FBT repository top-k",
        top_k_current,
        top_k_expected,
    )

    for name, sql in candidate_functions.items():
        actual = normalize(orm_query(session, sql, top_k_params))
        assert_equal(
            f"FBT {name} top-k",
            actual,
            top_k_expected,
        )

    print("FBT top-k truncation and tie-breaking: PASS")

    # Raising min_support to 3 should leave only companion A.
    threshold_params = {
        **params,
        "min_support": 3,
    }
    threshold_expected = [
        (str(products["a"].id), 3),
    ]

    threshold_current = normalize(
        get_frequently_bought_together(
            session,
            tenant_id,
            target_id,
            limit=FBT_LIMIT,
            min_support=3,
        )
    )
    assert_equal(
        "FBT repository minimum-support threshold",
        threshold_current,
        threshold_expected,
    )

    for name, sql in candidate_functions.items():
        actual = normalize(orm_query(session, sql, threshold_params))
        assert_equal(
            f"FBT {name} minimum-support threshold",
            actual,
            threshold_expected,
        )

    # Inactive target must return no recommendations.
    inactive_target_id = products["inactive_target"].id
    inactive_params = {
        **params,
        "product_id": inactive_target_id,
    }

    inactive_current = normalize(
        get_frequently_bought_together(
            session,
            tenant_id,
            inactive_target_id,
            limit=FBT_LIMIT,
            min_support=FBT_MIN_SUPPORT,
        )
    )
    assert_equal("FBT inactive target repository", inactive_current, [])

    for name, sql in candidate_functions.items():
        actual = normalize(orm_query(session, sql, inactive_params))
        assert_equal(f"FBT {name} inactive target", actual, [])

    print("FBT edge cases covered:")
    print("- paid, fulfilled, and partially_refunded orders count.")
    print("- pending, cancelled, and refunded orders do not count.")
    print("- Duplicate companion lines count once per order.")
    print("- Partially refunded companion lines with quantity remaining count.")
    print("- Fully refunded companion lines do not count.")
    print("- Fully refunded target lines exclude their order.")
    print("- Inactive target and companion products are excluded.")
    print("- Target product is never recommended to itself.")
    print("- Other-tenant orders do not contribute.")
    print("- Minimum support and UUID tie-breaking are verified.")


def main():
    url = baseline.build_database_url()

    engine = baseline.create_engine(
        url,
        pool_pre_ping=True,
        hide_parameters=True,
    )

    fixture_transaction = None
    benchmark_error = None

    try:
        with Session(engine) as session:
            original_counts = baseline.get_counts(session)

            print("========== DATABASE BASELINE ==========")
            print(original_counts)

            if original_counts != baseline.BASELINE_COUNTS:
                raise RuntimeError(
                    "Baseline counts mismatch. Refusing to run fixture."
                )

            session.rollback()

            fixture_transaction = session.begin()

            try:
                baseline.verify_identity(session)

                print("\n========== CREATE DETERMINISTIC FIXTURE ==========")
                fixture = create_fixture(session)
                print("Fixture created.")

                print("\n========== TRENDING CORRECTNESS ==========")
                verify_trending(session, fixture)

                print("\n========== FBT CORRECTNESS ==========")
                verify_fbt(session, fixture)

            except Exception as exc:
                benchmark_error = exc

            finally:
                if (
                    fixture_transaction is not None
                    and fixture_transaction.is_active
                ):
                    fixture_transaction.rollback()

            print("\n========== VERIFY ROLLBACK ==========")
            after_counts = baseline.get_counts(session)
            print(after_counts)

            if after_counts != original_counts:
                raise RuntimeError(
                    "Rollback verification failed. "
                    f"Before={original_counts}; after={after_counts}"
                )

            print("Rollback verification: PASS")

            if benchmark_error is not None:
                raise benchmark_error

        print("\nANALYTICS SQL EDGE-CASE VERIFICATION: PASS")

    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
