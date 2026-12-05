
import json
import logging
import shutil
from pathlib import Path
from uuid import UUID

from sqlalchemy.orm import Session

from bamo.ml.vector_store.index_manager import IndexManager
from bamo.ml.workers.tenant_lock import acquire_tenant_lock

logger = logging.getLogger(__name__)


def cleanup_tenant_generations(
    db: Session,
    index_manager: IndexManager,
    tenant_id: UUID | str,
) -> list[Path]:
    """
    Delete obsolete, valid FAISS generations for one tenant.

    The PostgreSQL tenant advisory lock must remain held until the
    caller commits or rolls back the supplied database session.

    Safety rules:
    - Preserve the generation referenced by manifest.json.
    - Validate the active snapshot before deleting anything.
    - Delete only directories named with canonical UUID hex strings.
    - Never delete temporary or unrecognized directories.
    - If the manifest or active snapshot is invalid, delete nothing.

    Returns:
        Paths of successfully deleted obsolete generations.
    """

    try:
        tenant_id = (
            tenant_id
            if isinstance(tenant_id, UUID)
            else UUID(str(tenant_id))
        )
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError(f"Invalid tenant ID: {tenant_id}") from exc

    # Coordinate with incremental workers and full rebuilds.
    # The caller must keep this transaction open until cleanup ends.
    acquire_tenant_lock(db, tenant_id)

    tenant_dir = index_manager.storage_dir / str(tenant_id)
    manifest_path = tenant_dir / "manifest.json"

    if not manifest_path.is_file():
        logger.warning(
            "Skipping generation cleanup: tenant manifest is missing "
            "for tenant %s.",
            tenant_id,
        )
        return []

    try:
        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )

        if not isinstance(manifest, dict):
            raise ValueError("Manifest must contain a JSON object.")

        if manifest.get("tenant_id") != str(tenant_id):
            raise ValueError("Manifest tenant ID does not match.")

        generation = manifest.get("generation")

        if (
            not isinstance(generation, str)
            or len(generation) != 32
            or generation != generation.lower()
        ):
            raise ValueError("Invalid active generation identifier.")

        active_generation = UUID(generation).hex

        if active_generation != generation:
            raise ValueError("Non-canonical active generation identifier.")

    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        logger.exception(
            "Skipping generation cleanup: tenant manifest is invalid "
            "for tenant %s.",
            tenant_id,
        )
        return []

    active_snapshot = tenant_dir / active_generation

    if not active_snapshot.is_dir():
        logger.error(
            "Skipping generation cleanup: active snapshot is missing "
            "for tenant %s.",
            tenant_id,
        )
        return []

    # Validate the complete active snapshot, including its FAISS index
    # and product mappings, before deleting any older generation.
    validation_manager = IndexManager(
        dimension=index_manager.dimension,
        storage_dir=index_manager.storage_dir,
    )

    try:
        validation_manager.load_tenant(tenant_id)
    except Exception:
        logger.exception(
            "Skipping generation cleanup: active snapshot validation "
            "failed for tenant %s.",
            tenant_id,
        )
        return []

    deleted_generations = []

    for candidate in tenant_dir.iterdir():
        if not candidate.is_dir():
            continue

        # Only generated UUID-hex directories are eligible.
        # Temporary and unknown directories are deliberately preserved.
        try:
            candidate_generation = UUID(candidate.name).hex
        except (ValueError, TypeError, AttributeError):
            continue

        if (
            candidate_generation != candidate.name
            or candidate_generation == active_generation
        ):
            continue

        shutil.rmtree(candidate)

        deleted_generations.append(candidate)

        logger.info(
            "Deleted obsolete index generation %s for tenant %s.",
            candidate_generation,
            tenant_id,
        )

    return deleted_generations
