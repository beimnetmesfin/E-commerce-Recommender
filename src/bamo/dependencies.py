
from fastapi import Depends, Header, HTTPException, Request, status
from sqlalchemy.orm import Session

from bamo.authentication.service import (
    AuthenticationError,
    authenticate_api_key,
)
from bamo.core.admin_security import (
    AdminConfigurationError,
    verify_admin_token,
)
from bamo.core.rate_limiting import enforce_rate_limit
from bamo.database.models.tenant import Tenant
from bamo.database.session import get_db


def get_current_tenant(
    request: Request,
    db: Session = Depends(get_db),
    api_key: str | None = Header(
        default=None,
        alias="X-API-Key",
    ),
) -> Tenant:
    """Authenticate the request and enforce its tenant rate limit."""

    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key is required.",
        )

    try:
        tenant = authenticate_api_key(
            db=db,
            raw_api_key=api_key,
        )

        enforce_rate_limit(
            request,
            scope="tenant",
            identity=str(tenant.id),
            limit=request.app.state.settings.rate_limit_tenant_requests,
        )

        db.commit()
        return tenant

    except AuthenticationError:
        db.rollback()

        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or inactive API key.",
        )

    except Exception:
        db.rollback()
        raise


def require_admin(
    request: Request,
    authorization: str | None = Header(
        default=None,
        alias="Authorization",
    ),
) -> None:
    """Authenticate a platform administrator and enforce its rate limit."""

    if not authorization:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Administrator authentication is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    scheme, separator, token = authorization.partition(" ")

    if (
        not separator
        or scheme.lower() != "bearer"
        or not token.strip()
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid administrator credentials.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        valid = verify_admin_token(token.strip())

    except AdminConfigurationError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Administrator authentication is not configured.",
        )

    if not valid:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid administrator credentials.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    enforce_rate_limit(
        request,
        scope="admin",
        identity="platform-admin",
        limit=request.app.state.settings.rate_limit_admin_requests,
    )
