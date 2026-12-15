
from pathlib import Path
from uuid import UUID


class UnsafeStoragePathError(ValueError):
    """Raised when a tenant storage path is redirected or unsafe."""


class TenantStoragePaths:
    """Validate filesystem boundaries for tenant index snapshots."""

    def __init__(self, storage_dir: str | Path):
        self.storage_dir = Path(storage_dir)

    @staticmethod
    def is_redirected(path: Path) -> bool:
        """Detect symbolic links and Windows junctions."""
        return path.is_symlink() or path.is_junction()

    def _validate_tenant_id(self, tenant_id: UUID) -> UUID:
        if not isinstance(tenant_id, UUID):
            raise UnsafeStoragePathError(
                "Tenant storage requires a valid UUID."
            )
        return tenant_id

    def _root(self, create: bool = False) -> Path:
        """Return the canonical configured storage root."""
        if create:
            self.storage_dir.mkdir(parents=True, exist_ok=True)

        if not self.storage_dir.exists():
            raise FileNotFoundError(
                "Tenant index storage directory does not exist."
            )

        root = self.storage_dir.resolve(strict=True)

        if not root.is_dir():
            raise UnsafeStoragePathError(
                "Tenant index storage root is not a directory."
            )

        return root

    def validate_directory(
        self,
        parent: Path,
        child: Path,
        *,
        create: bool = False,
    ) -> Path:
        """Validate that a directory is a real direct child."""

        # A missing parent is valid for a non-creating lookup.
        if not parent.exists():
            if create:
                raise FileNotFoundError(
                    "Parent tenant storage directory does not exist."
                )
            return child

        parent = parent.resolve(strict=True)

        if not parent.is_dir():
            raise UnsafeStoragePathError(
                "Expected a parent storage directory."
            )

        if self.is_redirected(child):
            raise UnsafeStoragePathError(
                "Redirected tenant storage directories are not allowed."
            )

        if not child.exists():
            if not create:
                return child
            child.mkdir()

        if self.is_redirected(child):
            raise UnsafeStoragePathError(
                "Redirected tenant storage directories are not allowed."
            )

        if not child.is_dir():
            raise UnsafeStoragePathError(
                "Expected a tenant storage directory."
            )

        resolved = child.resolve(strict=True)

        if resolved.parent != parent:
            raise UnsafeStoragePathError(
                "Tenant storage directory escapes its expected parent."
            )

        return resolved

    def tenant_directory(
        self,
        tenant_id: UUID,
        *,
        create: bool = False,
    ) -> Path:
        """Return a validated directory belonging to exactly one tenant."""
        tenant_id = self._validate_tenant_id(tenant_id)
        root = self._root(create=create)
        tenant_dir = root / str(tenant_id)

        return self.validate_directory(
            root,
            tenant_dir,
            create=create,
        )

    def generation_directory(
        self,
        tenant_id: UUID,
        generation: str,
        *,
        create: bool = False,
    ) -> Path:
        """Return a validated generation directory for one tenant."""
        tenant_id = self._validate_tenant_id(tenant_id)

        if (
            not isinstance(generation, str)
            or len(generation) != 32
            or generation != generation.lower()
        ):
            raise UnsafeStoragePathError(
                "Invalid generation directory identifier."
            )

        try:
            if UUID(generation).hex != generation:
                raise ValueError
        except (ValueError, TypeError, AttributeError) as exc:
            raise UnsafeStoragePathError(
                "Invalid generation directory identifier."
            ) from exc

        tenant_dir = self.tenant_directory(
            tenant_id,
            create=create,
        )

        generation_dir = tenant_dir / generation

        return self.validate_directory(
            tenant_dir,
            generation_dir,
            create=create,
        )

    def file_path(
        self,
        directory: Path,
        filename: str,
        *,
        require_exists: bool = False,
    ) -> Path:
        """Validate a file directly inside a validated directory."""
        if (
            not isinstance(filename, str)
            or not filename
            or filename in {".", ".."}
            or Path(filename).name != filename
        ):
            raise UnsafeStoragePathError(
                "Invalid tenant storage filename."
            )

        if self.is_redirected(directory):
            raise UnsafeStoragePathError(
                "Redirected tenant storage directories are not allowed."
            )

        if not directory.is_dir():
            raise UnsafeStoragePathError(
                "Expected a tenant storage directory."
            )

        parent = directory.resolve(strict=True)
        file_path = parent / filename

        if self.is_redirected(file_path):
            raise UnsafeStoragePathError(
                "Redirected tenant storage files are not allowed."
            )

        if not file_path.exists():
            if require_exists:
                raise FileNotFoundError(
                    "Required tenant index file does not exist."
                )
            return file_path

        if not file_path.is_file():
            raise UnsafeStoragePathError(
                "Expected a regular tenant index file."
            )

        resolved = file_path.resolve(strict=True)

        if resolved.parent != parent:
            raise UnsafeStoragePathError(
                "Tenant index file escapes its expected directory."
            )

        return resolved
