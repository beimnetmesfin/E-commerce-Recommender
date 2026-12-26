import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns
from uuid import UUID

from dotenv import dotenv_values
from sqlalchemy import create_engine, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from bamo.database.models.product import Product
from bamo.catalog.schemas import ProductResponse
from bamo.recommendation.schemas import (
    ColdStartRecommendationItem,
    ColdStartRecommendationsResponse,
)


DATABASE_NAME = "bamo_perf_test"
TENANT_ID = UUID("4af9c69c-5997-4239-9136-f1cb64686ec7")
LIMIT = 10
WARMUP = 30
ITERATIONS = 300


def percentile(values: list[float], percent: float) -> float:
    ordered = sorted(values)
    index = math.ceil((len(ordered) - 1) * percent)
    return ordered[index]


def measure(function) -> dict:
    for _ in range(WARMUP):
        function()

    samples = []

    for _ in range(ITERATIONS):
        start = perf_counter_ns()
        function()
        elapsed = perf_counter_ns() - start
        samples.append(elapsed / 1_000_000)

    return {
        "median_ms": round(statistics.median(samples), 4),
        "p95_ms": round(percentile(samples, 0.95), 4),
        "p99_ms": round(percentile(samples, 0.99), 4),
        "iterations": ITERATIONS,
    }


def main() -> None:
    values = dotenv_values(".env")
    database_url = values.get("BAMO_SECURITY_APP_DATABASE_URL")

    if not database_url:
        raise RuntimeError(
            "BAMO_SECURITY_APP_DATABASE_URL is missing from .env"
        )

    url = make_url(database_url).set(
        drivername="postgresql+psycopg",
        database=DATABASE_NAME,
    )

    engine = create_engine(
        url,
        pool_pre_ping=True,
        hide_parameters=True,
    )

    try:
        with Session(engine) as session:
            database, role = session.execute(
                text("SELECT current_database(), current_user")
            ).one()

            if database != DATABASE_NAME:
                raise RuntimeError("Unexpected database.")

            if role != "bamo_app":
                raise RuntimeError("Unexpected database role.")

            products = session.scalars(
                select(Product)
                .where(
                    Product.tenant_id == TENANT_ID,
                    Product.is_active.is_(True),
                )
                .order_by(Product.id)
                .limit(LIMIT)
            ).all()

            if len(products) != LIMIT:
                raise RuntimeError(
                    f"Expected {LIMIT} products; found {len(products)}."
                )

            def build_product_responses():
                return [
                    ProductResponse.model_validate(product)
                    for product in products
                ]

            def build_response():
                items = [
                    ColdStartRecommendationItem(
                        product=product,
                        score=None,
                    )
                    for product in products
                ]

                return ColdStartRecommendationsResponse(
                    items=items,
                    total=len(items),
                )

            response = build_response()
            serialized = response.model_dump_json()

            def serialize_response():
                return response.model_dump_json()

            def build_and_serialize():
                return build_response().model_dump_json()

            results = {
                "product_response_validation": measure(
                    build_product_responses
                ),
                "complete_response_model_construction": measure(
                    build_response
                ),
                "json_serialization_only": measure(
                    serialize_response
                ),
                "model_construction_plus_json_serialization": measure(
                    build_and_serialize
                ),
            }

            report = {
                "database": database,
                "role": role,
                "tenant_id": str(TENANT_ID),
                "products": len(products),
                "warmup": WARMUP,
                "iterations": ITERATIONS,
                "serialized_json_bytes": len(serialized.encode("utf-8")),
                "results": results,
            }

            print(json.dumps(report, indent=2))

            output_dir = Path("benchmarks") / "results"
            output_dir.mkdir(parents=True, exist_ok=True)

            timestamp = datetime.now(timezone.utc).strftime(
                "%Y%m%dT%H%M%SZ"
            )
            output_file = output_dir / (
                f"bamo_response_serialization_{timestamp}.json"
            )

            output_file.write_text(
                json.dumps(report, indent=2),
                encoding="utf-8",
            )

            print(f"\nReport saved: {output_file}")

    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
