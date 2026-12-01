
from fastapi import Depends, Header, HTTPException, status
from sqlalchemy.orm import Session

from bamo.authentication.service import (
    AuthenticationError,
    authenticate_api_key,
)
from bamo.core.admin_security import (
    AdminConfigurationError,
    verify_admin_token,
)
from bamo.database.models.tenant import Tenant
from bamo.database.session import get_db


def get_current_tenant(
    db: Session = Depends(get_db),
    api_key: str | None = Header(
        default=None,
        alias="X-API-Key",
    ),
) -> Tenant:
    """Authenticate the request and return its tenant."""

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
    authorization: str | None = Header(
        default=None,
        alias="Authorization",
    ),
) -> None:
    """Authenticate a platform administrator using a Bearer token."""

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
