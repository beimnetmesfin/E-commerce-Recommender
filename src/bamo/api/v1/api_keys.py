
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from bamo.authentication.api_keys import (
    create_api_key as build_api_key,
)
from bamo.authentication.management import (
    list_api_keys,
    revoke_api_key,
    rotate_api_key,
)
from bamo.authentication.schemas import APIKeyCreateRequest
from bamo.database.models.tenant import Tenant
from bamo.database.session import get_db
from bamo.dependencies import get_current_tenant


router = APIRouter(
    prefix="/auth/api-keys",
    tags=["API Key Management"],
)


@router.post("/", status_code=status.HTTP_201_CREATED)
def create_api_key_endpoint(
    request: APIKeyCreateRequest,
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """Create an API key for the authenticated tenant."""

    api_key_record, raw_api_key = build_api_key(
        tenant_id=tenant.id,
        name=request.name,
        expires_at=request.expires_at,
    )

    try:
        db.add(api_key_record)
        db.commit()
        db.refresh(api_key_record)
    except Exception:
        db.rollback()
        raise

    return {
        "message": "API key created successfully.",
        "api_key": raw_api_key,
        "id": str(api_key_record.id),
        "name": api_key_record.name,
        "key_prefix": api_key_record.key_prefix,
        "created_at": api_key_record.created_at,
        "expires_at": api_key_record.expires_at,
    }


@router.get("/")
def list_api_keys_endpoint(
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """List API keys belonging to the authenticated tenant."""

    api_keys = list_api_keys(
        db=db,
        tenant_id=tenant.id,
    )

    return {
        "api_keys": [
            {
                "id": str(api_key.id),
                "name": api_key.name,
                "key_prefix": api_key.key_prefix,
                "is_active": api_key.is_active,
                "created_at": api_key.created_at,
                "expires_at": api_key.expires_at,
                "last_used_at": api_key.last_used_at,
            }
            for api_key in api_keys
        ],
        "total": len(api_keys),
    }


@router.post("/{api_key_id}/rotate")
def rotate_api_key_endpoint(
    api_key_id: UUID,
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """Rotate an API key belonging to the authenticated tenant."""

    result = rotate_api_key(
        db=db,
        tenant_id=tenant.id,
        api_key_id=api_key_id,
    )

    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Active API key not found.",
        )

    new_api_key, raw_api_key = result

    return {
        "message": "API key rotated successfully.",
        "api_key": raw_api_key,
        "id": str(new_api_key.id),
        "name": new_api_key.name,
        "key_prefix": new_api_key.key_prefix,
        "created_at": new_api_key.created_at,
        "expires_at": new_api_key.expires_at,
    }


@router.delete("/{api_key_id}")
def revoke_api_key_endpoint(
    api_key_id: UUID,
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """Revoke an API key belonging to the authenticated tenant."""

    revoked = revoke_api_key(
        db=db,
        tenant_id=tenant.id,
        api_key_id=api_key_id,
    )

    if not revoked:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="API key not found.",
        )

    return {
        "message": "API key revoked successfully.",
        "api_key_id": str(api_key_id),
    }
