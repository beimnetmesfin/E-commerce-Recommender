import json
import logging
import shutil
from pathlib import Path
from uuid import UUID

from sqlalchemy.orm import Session

from bamo.ml.vector_store.index_manager import IndexManager
from bamo.ml.vector_store.storage_paths import (
    TenantStoragePaths,
    UnsafeStoragePathError,
)
from bamo.ml.workers.safe_logging import log_safe_exception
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
    - Delete only canonical UUID generation directories.
    - Reject redirected tenant and generation directories.
    - Validate all eligible deletion targets before deleting any.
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

    storage_paths = TenantStoragePaths(index_manager.storage_dir)

    try:
        tenant_dir = storage_paths.tenant_directory(tenant_id)

        manifest_path = storage_paths.file_path(
            tenant_dir,
            "manifest.json",
            require_exists=True,
        )

    except FileNotFoundError:
        logger.warning(
            "Skipping generation cleanup: tenant manifest is missing "
            "for tenant %s.",
            tenant_id,
        )
        return []

    except (OSError, UnsafeStoragePathError) as exc:
        log_safe_exception(
            logger,
            logging.ERROR,
            "Skipping generation cleanup: tenant storage path is unsafe "
            "for tenant %s.",
            tenant_id,
            error=exc,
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
            raise ValueError(
                "Non-canonical active generation identifier."
            )

    except (OSError, ValueError, TypeError, KeyError) as exc:
        log_safe_exception(
            logger,
            logging.ERROR,
            "Skipping generation cleanup: tenant manifest is invalid "
            "for tenant %s.",
            tenant_id,
            error=exc,
        )
        return []

    # Validate the active generation directory without following
    # symbolic links or Windows junctions.
    try:
        active_snapshot = storage_paths.generation_directory(
            tenant_id,
            active_generation,
        )

        if not active_snapshot.is_dir():
            logger.error(
                "Skipping generation cleanup: active snapshot is missing "
                "for tenant %s.",
                tenant_id,
            )
            return []

    except (OSError, UnsafeStoragePathError) as exc:
        log_safe_exception(
            logger,
            logging.ERROR,
            "Skipping generation cleanup: active snapshot path is unsafe "
            "for tenant %s.",
            tenant_id,
            error=exc,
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

    except Exception as exc:
        log_safe_exception(
            logger,
            logging.ERROR,
            "Skipping generation cleanup: active snapshot validation "
            "failed for tenant %s.",
            tenant_id,
            error=exc,
        )
        return []

    # Build a complete deletion plan before deleting anything.
    # A redirected eligible generation makes cleanup abort entirely.
    deletion_candidates: list[tuple[str, Path]] = []

    try:
        for candidate in tenant_dir.iterdir():

            # Ignore redirected paths before checking whether they
            # represent directories.
            if storage_paths.is_redirected(candidate):
                try:
                    candidate_generation = UUID(candidate.name).hex
                except (ValueError, TypeError, AttributeError):
                    continue

                if (
                    candidate_generation == candidate.name
                    and candidate_generation != active_generation
                ):
                    raise UnsafeStoragePathError(
                        "Obsolete generation directory is redirected."
                    )

                continue

            if not candidate.is_dir():
                continue

            # Temporary and unrecognized directories are preserved.
            try:
                candidate_generation = UUID(candidate.name).hex
            except (ValueError, TypeError, AttributeError):
                continue

            if (
                candidate_generation != candidate.name
                or candidate_generation == active_generation
            ):
                continue

            safe_candidate = storage_paths.generation_directory(
                tenant_id,
                candidate_generation,
            )

            deletion_candidates.append(
                (candidate_generation, safe_candidate)
            )

    except (OSError, UnsafeStoragePathError) as exc:
        log_safe_exception(
            logger,
            logging.ERROR,
            "Skipping generation cleanup: an obsolete generation path "
            "is unsafe for tenant %s.",
            tenant_id,
            error=exc,
        )
        return []

    # All deletion targets have now been checked.
    deleted_generations = []

    for candidate_generation, candidate_path in deletion_candidates:

        # Revalidate immediately before deletion.
        try:
            safe_candidate = storage_paths.generation_directory(
                tenant_id,
                candidate_generation,
            )

            if safe_candidate != candidate_path:
                raise UnsafeStoragePathError(
                    "Generation path changed during cleanup."
                )

            shutil.rmtree(safe_candidate)

        except (OSError, UnsafeStoragePathError) as exc:
            log_safe_exception(
                logger,
                logging.ERROR,
                "Stopped generation cleanup: deletion target became "
                "unsafe or could not be deleted for tenant %s.",
                tenant_id,
                error=exc,
            )
            break

        deleted_generations.append(safe_candidate)

        logger.info(
            "Deleted obsolete index generation %s for tenant %s.",
            candidate_generation,
            tenant_id,
        )

    return deleted_generations
