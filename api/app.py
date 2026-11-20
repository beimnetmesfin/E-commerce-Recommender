
import json
from datetime import datetime, timezone
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.config import products_file
from app.data_loader import DataLoader

from api.event_database import (
    create_event_table,
    save_event,
    get_events,
)

from app.recommendation_engine import (
    recommend_for_user,
    get_similar_products,
)


# =========================================================
# 1. FASTAPI APPLICATION
# =========================================================

app = FastAPI(
    title="Ye-buna Recommendation API",
    description="E-commerce API with product data, recommendations, and user behavior tracking",
    version="0.4.0",
)


# =========================================================
# 2. CORS CONFIGURATION
# =========================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:8000",
        "http://localhost:8000",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================
# 3. GLOBAL PRODUCT DATA
# =========================================================

products_df = None


# =========================================================
# 4. EVENT INPUT MODEL
# =========================================================

class EventInput(BaseModel):
    user_id: str = Field(min_length=1, max_length=100)

    item_id: int = Field(gt=0)

    event_type: Literal[
        "view",
        "click",
        "like",
        "add_to_cart",
        "purchase",
        "skip",
    ]


# =========================================================
# 5. HELPER FUNCTION: DATAFRAME TO JSON RECORDS
# =========================================================

def dataframe_to_records(dataframe):

    if dataframe is None or dataframe.empty:
        return []

    return json.loads(
        dataframe.to_json(
            orient="records",
            date_format="iso",
        )
    )


# =========================================================
# 6. APPLICATION STARTUP
# =========================================================

@app.on_event("startup")
def initialize_application():

    global products_df

    # Initialize event database
    create_event_table()

    # Load products from the existing CSV dataset
    products_df = DataLoader(
        products_path=products_file
    ).load_products()

    print("=" * 50)
    print("YE-BUNA API STARTED SUCCESSFULLY")
    print("=" * 50)

    print(f"Products loaded: {len(products_df)}")
    print(f"Product dataset: {products_file}")

    print("=" * 50)


# =========================================================
# 7. HOME AND HEALTH ENDPOINTS
# =========================================================

@app.get("/")
def home():

    return {
        "message": "Ye-buna Recommendation API is running",
        "status": "ok",
        "products_loaded": (
            len(products_df)
            if products_df is not None
            else 0
        ),
    }


@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "products_loaded": (
            len(products_df)
            if products_df is not None
            else 0
        ),
    }


# =========================================================
# 8. PRODUCT ENDPOINTS
# =========================================================

@app.get("/api/products")
def list_products(
    limit: int = Query(default=24, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    category: str | None = None,
    q: str | None = None,
):

    if products_df is None:
        raise HTTPException(
            status_code=503,
            detail="Products are not loaded",
        )

    # Work with a copy to preserve the original dataset
    filtered_products = products_df.copy()

    # -----------------------------------------------------
    # Filter products by category
    # -----------------------------------------------------

    if category:

        filtered_products = filtered_products[
            filtered_products["category"]
            .astype(str)
            .str.lower()
            == category.lower()
        ]

    # -----------------------------------------------------
    # Search by title, description, category, and tags
    # -----------------------------------------------------

    if q:

        search_columns = [
            column
            for column in [
                "title",
                "description",
                "category",
                "tags",
            ]
            if column in filtered_products.columns
        ]

        if search_columns:

            search_mask = (
                filtered_products[search_columns]
                .fillna("")
                .astype(str)
                .apply(
                    lambda column: column.str.contains(
                        q,
                        case=False,
                        regex=False,
                    )
                )
                .any(axis=1)
            )

            filtered_products = filtered_products[
                search_mask
            ]

    # -----------------------------------------------------
    # Pagination
    # -----------------------------------------------------

    total = len(filtered_products)

    result = filtered_products.iloc[
        offset:offset + limit
    ]

    return {
        "items": dataframe_to_records(result),
        "total": total,
        "limit": limit,
        "offset": offset,
    }


# ---------------------------------------------------------
# Get one product by item_id
# ---------------------------------------------------------

@app.get("/api/products/{item_id}")
def get_product(item_id: int):

    if products_df is None:
        raise HTTPException(
            status_code=503,
            detail="Products are not loaded",
        )

    product = products_df[
        products_df["item_id"].astype(str)
        == str(item_id)
    ]

    if product.empty:

        raise HTTPException(
            status_code=404,
            detail=f"Product {item_id} not found",
        )

    return dataframe_to_records(product)[0]


# =========================================================
# 9. USER EVENT TRACKING
# =========================================================

@app.post("/api/events")
@app.post("/events")
def create_event(event: EventInput):

    timestamp = datetime.now(
        timezone.utc
    ).isoformat()

    try:

        save_event(
            user_id=event.user_id.strip(),
            item_id=event.item_id,
            event_type=event.event_type,
            timestamp=timestamp,
        )

        return {
            "status": "saved",
            "user_id": event.user_id,
            "item_id": event.item_id,
            "event_type": event.event_type,
            "timestamp": timestamp,
        }

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail="Could not save event",
        ) from exc


# ---------------------------------------------------------
# Get recorded user events
# ---------------------------------------------------------

@app.get("/api/events")
@app.get("/events")
def list_events():

    return get_events()


# =========================================================
# 10. PERSONALIZED RECOMMENDATIONS
# =========================================================

@app.get("/api/recommendations/personalized")
def get_personalized_recommendations(
    user_id: str,
    top_k: int = Query(
        default=10,
        ge=1,
        le=50,
    ),
):

    try:

        recommendations = recommend_for_user(
            user_id=user_id,
            top_k=top_k,
        )

        records = dataframe_to_records(
            recommendations
        )

        return {
            "user_id": user_id,
            "count": len(records),
            "items": records,
            "recommendations": records,
        }

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


# Preserve the previous personalized recommendation route
@app.get("/recommendations/{user_id}")
def get_recommendations(
    user_id: str,
    top_k: int = Query(
        default=10,
        ge=1,
        le=50,
    ),
):

    return get_personalized_recommendations(
        user_id=user_id,
        top_k=top_k,
    )


# =========================================================
# 11. SIMILAR PRODUCT RECOMMENDATIONS
# =========================================================

@app.get("/api/recommendations/similar/{item_id}")
def get_similar_items_api(
    item_id: int,
    top_k: int = Query(
        default=10,
        ge=1,
        le=50,
    ),
):

    try:

        similar_products = get_similar_products(
            item_id=item_id,
            top_k=top_k,
        )

        records = dataframe_to_records(
            similar_products
        )

        return {
            "item_id": item_id,
            "count": len(records),
            "items": records,
            "similar_products": records,
        }

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


# Preserve the previous similar product route
@app.get("/items/{item_id}/similar")
def get_similar_items(
    item_id: int,
    top_k: int = Query(
        default=4,
        ge=1,
        le=50,
    ),
):

    return get_similar_items_api(
        item_id=item_id,
        top_k=top_k,
    )
