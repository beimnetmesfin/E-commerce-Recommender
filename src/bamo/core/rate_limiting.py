
from fastapi import HTTPException, Request, status

from bamo.caching.rate_limiter import (
    RateLimiterUnavailable,
)


def enforce_rate_limit(
    request: Request,
    *,
    scope: str,
    identity: str,
    limit: int,
) -> None:
    """Apply a configured distributed rate limit to a request."""

    settings = request.app.state.settings

    if not settings.rate_limit_enabled:
        return

    limiter = getattr(
        request.app.state,
        "rate_limiter",
        None,
    )

    if limiter is None:
        if settings.app_env == "production":
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Rate limiting is temporarily unavailable.",
            )

        return

    try:
        result = limiter.check(
            scope=scope,
            identity=identity,
            limit=limit,
            window_seconds=settings.rate_limit_window_seconds,
        )

    except RateLimiterUnavailable:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Rate limiting is temporarily unavailable.",
        )

    if not result.allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please retry later.",
            headers={
                "Retry-After": str(result.retry_after),
                "X-RateLimit-Limit": str(result.limit),
                "X-RateLimit-Remaining": "0",
            },
        )
