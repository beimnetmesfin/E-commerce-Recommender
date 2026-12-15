
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from bamo.api.v1.router import api_router
from bamo.caching.metrics import CacheMetrics
from bamo.caching.rate_limiter import RateLimiter
from bamo.caching.redis_client import RedisConnectionManager
from bamo.config import get_settings
from bamo.core.rate_limiting import enforce_rate_limit
from bamo.core.request_size_limit import (
    MAX_REQUEST_BODY_BYTES,
    RequestBodyLimitMiddleware,
)
from bamo.database.session import dispose_database_engine


logger = logging.getLogger(__name__)


SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Content-Security-Policy": (
        "default-src 'none'; frame-ancestors 'none'"
    ),
    "Cache-Control": "no-store",
}

PRODUCTION_BLOCKED_DOCUMENTATION_PATHS = {
    "/docs",
    "/redoc",
    "/openapi.json",
    "/docs/oauth2-redirect",
}


class ConfigurableTrustedHostMiddleware:
    """Apply the configured host allowlist when production is active."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return

        application = scope.get("app")
        state = getattr(application, "state", None)
        settings = getattr(state, "settings", None)

        if getattr(settings, "app_env", None) != "production":
            await self.app(scope, receive, send)
            return

        allowed_hosts = getattr(settings, "allowed_hosts", ())

        # Missing production configuration fails closed.
        validator = TrustedHostMiddleware(
            self.app,
            allowed_hosts=list(allowed_hosts),
            www_redirect=False,
        )

        # DNS hostnames are case-insensitive. Normalize the Host header
        # before passing it to Starlette's trusted-host validator.
        normalized_scope = dict(scope)
        normalized_scope["headers"] = [
            (
                name,
                value.lower() if name.lower() == b"host" else value,
            )
            for name, value in scope.get("headers", [])
        ]

        await validator(normalized_scope, receive, send)


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Initialize and release shared application resources."""

    settings = get_settings()
    redis_manager = RedisConnectionManager(settings)

    application.state.settings = settings
    application.state.redis_manager = redis_manager
    application.state.redis_client = None
    application.state.rate_limiter = None
    application.state.cache_metrics = CacheMetrics()

    try:
        redis_manager.connect()
        application.state.redis_client = redis_manager.client

        if settings.rate_limit_enabled:
            if redis_manager.client is None:
                if settings.app_env == "production":
                    raise RuntimeError(
                        "Production cannot start without Redis "
                        "for distributed rate limiting."
                    )

                logger.warning(
                    "Rate limiting is enabled but Redis is unavailable. "
                    "Development requests will fail open."
                )

            else:
                application.state.rate_limiter = RateLimiter(
                    redis_manager.client,
                    fail_closed=settings.app_env == "production",
                )

        yield

    finally:
        # Always attempt Redis cleanup, even if database disposal fails.
        try:
            dispose_database_engine()
        finally:
            try:
                redis_manager.close()
            finally:
                application.state.redis_client = None
                application.state.rate_limiter = None


app = FastAPI(
    title="BAMO API",
    description="Multi-tenant AI recommendation platform",
    version="0.1.0",
    debug=False,
    lifespan=lifespan,
)

app.add_middleware(
    RequestBodyLimitMiddleware,
    max_body_size=MAX_REQUEST_BODY_BYTES,
)
app.add_middleware(ConfigurableTrustedHostMiddleware)


@app.exception_handler(RequestValidationError)
async def handle_validation_exception(
    request: Request,
    exc: RequestValidationError,
):
    """Return validation details without echoing submitted values."""

    errors = [
        {
            key: value
            for key, value in error.items()
            if key != "input"
        }
        for error in exc.errors()
    ]

    return JSONResponse(
        status_code=422,
        content={"detail": jsonable_encoder(errors)},
    )


@app.exception_handler(Exception)
async def handle_unexpected_exception(
    request: Request,
    exc: Exception,
):
    """Return a generic response for unexpected application errors."""

    logger.error(
        "Unhandled application exception. Exception type: %s",
        type(exc).__name__,
    )

    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error."
        },
        headers=SECURITY_HEADERS,
    )


@app.middleware("http")
async def apply_ip_rate_limit(
    request: Request,
    call_next,
):
    """Apply an IP-level limit before API authentication."""

    if (
        request.url.path.startswith("/api/v1/")
        and request.app.state.settings.rate_limit_enabled
    ):
        client = request.client
        client_ip = client.host if client is not None else "unknown"

        try:
            enforce_rate_limit(
                request,
                scope="ip",
                identity=client_ip,
                limit=request.app.state.settings.rate_limit_ip_requests,
            )

        except HTTPException as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={"detail": exc.detail},
                headers=exc.headers,
            )

    return await call_next(request)


@app.middleware("http")
async def restrict_production_documentation(
    request: Request,
    call_next,
):
    """Hide interactive API documentation in production."""

    settings = request.app.state.settings

    if (
        settings.app_env == "production"
        and request.url.path in PRODUCTION_BLOCKED_DOCUMENTATION_PATHS
    ):
        return JSONResponse(
            status_code=404,
            content={"detail": "Not Found"},
        )

    return await call_next(request)


@app.middleware("http")
async def apply_security_headers(
    request: Request,
    call_next,
):
    """Attach security headers to every HTTP response."""

    response = await call_next(request)

    for header_name, header_value in SECURITY_HEADERS.items():
        response.headers[header_name] = header_value

    return response


@app.get("/health", tags=["Health"])
def health_check():
    return {
        "status": "healthy",
        "service": "BAMO API",
        "version": app.version,
    }


app.include_router(api_router)
