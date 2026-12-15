
from fastapi import APIRouter

from bamo.api.v1.authentication import (
    router as authentication_router,
)
from bamo.api.v1.api_keys import (
    router as api_keys_router,
)
from bamo.api.v1.tenants import (
    router as tenants_router,
)
from bamo.api.v1.admin import (
    router as admin_router,
)
from bamo.api.v1.products import (
    router as products_router,
)
from bamo.api.v1.customers import (
    router as customers_router,
)
from bamo.api.v1.events import (
    router as events_router,
)
from bamo.api.v1.recommendations import (
    router as recommendations_router,
)
from bamo.api.v1.orders import (
    router as orders_router,
)


api_router = APIRouter(prefix="/api/v1")

api_router.include_router(authentication_router)
api_router.include_router(api_keys_router)
api_router.include_router(tenants_router)
api_router.include_router(admin_router)
api_router.include_router(products_router)
api_router.include_router(customers_router)
api_router.include_router(events_router)
api_router.include_router(recommendations_router)
api_router.include_router(orders_router)
