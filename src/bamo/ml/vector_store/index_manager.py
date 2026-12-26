
import json
import os
import shutil

from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from typing import Sequence
from uuid import UUID, uuid4

import numpy as np

from bamo.ml.vector_store.faiss_store import FaissStore
from bamo.ml.vector_store.storage_paths import (
    TenantStoragePaths,
    UnsafeStoragePathError,
)


@dataclass
class TenantIndex:
    """In-memory index and product ID mappings for one tenant."""

    store: FaissStore
    product_to_vector_id: dict[UUID, int] = field(default_factory=dict)
    vector_to_product_id: dict[int, UUID] = field(default_factory=dict)
    next_vector_id: int = 1
    generation: str | None = None


class IndexManager:
    """
    Manage isolated FAISS indexes for multiple BAMO tenants.

    Each tenant receives an independent FAISS index and lock.

    The manager lock protects only the in-memory registries.
    Tenant locks protect each tenant's FAISS index, UUID mappings,
    and persistence operations.

    Lock ordering:
        1. Obtain a tenant lock from the registry.
        2. Release the manager lock.
        3. Acquire the tenant lock.
        4. Acquire the manager lock briefly when accessing the
           tenant index registry.

    The manager lock is never held while waiting for a tenant lock
    or performing filesystem/FAISS operations.
    """

    def __init__(
        self,
        dimension: int = 384,
        storage_dir: str | Path = "models/tenant_indexes",
    ) -> None:
        if (
            not isinstance(dimension, int)
            or isinstance(dimension, bool)
            or dimension <= 0
        ):
            raise ValueError("Dimension must be a positive integer.")

        self.dimension = dimension
        self.storage_dir = Path(storage_dir)
        self._storage_paths = TenantStoragePaths(self.storage_dir)

        self._tenant_indexes: dict[UUID, TenantIndex] = {}

        # Protects only the two registries above and below.
        self._lock = RLock()

        # Lock objects are retained after unload to prevent two
        # different lock objects being created for the same tenant
        # during concurrent operations.
        self._tenant_locks: dict[UUID, RLock] = {}

    def _get_tenant_lock(self, tenant_id: UUID) -> RLock:
        """Return the stable lock associated with one tenant."""
        with self._lock:
            tenant_lock = self._tenant_locks.get(tenant_id)

            if tenant_lock is None:
                tenant_lock = RLock()
                self._tenant_locks[tenant_id] = tenant_lock

            return tenant_lock

    @staticmethod
    def _parse_uuid(value: UUID | str, field_name: str) -> UUID:
        """Validate and normalize a UUID."""
        try:
            return value if isinstance(value, UUID) else UUID(str(value))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError(
                f"Invalid {field_name}: {value}"
            ) from exc

    def _get_or_create_index(self, tenant_id: UUID) -> TenantIndex:
        """
        Get an existing tenant index or create a new one.

        The caller must hold the manager lock.
        """
        if tenant_id not in self._tenant_indexes:
            self._tenant_indexes[tenant_id] = TenantIndex(
                store=FaissStore(dimension=self.dimension)
            )

        return self._tenant_indexes[tenant_id]

    def is_tenant_loaded(self, tenant_id: UUID | str) -> bool:
        """Check whether a tenant index is loaded in memory."""
        tenant_id = self._parse_uuid(tenant_id, "tenant ID")
        tenant_lock = self._get_tenant_lock(tenant_id)

        with tenant_lock:
            with self._lock:
                return tenant_id in self._tenant_indexes

    def get_product_count(self, tenant_id: UUID | str) -> int:
        """Return the number of indexed products for one tenant."""
        tenant_id = self._parse_uuid(tenant_id, "tenant ID")
        tenant_lock = self._get_tenant_lock(tenant_id)

        with tenant_lock:
            with self._lock:
                tenant_index = self._tenant_indexes.get(tenant_id)

            if tenant_index is None:
                raise KeyError(
                    f"No index is loaded for tenant {tenant_id}."
                )

            return tenant_index.store.ntotal

    @staticmethod
    def _validate_product_batch(
        product_ids: Sequence[UUID | str],
        embeddings: np.ndarray,
    ) -> tuple[list[UUID], np.ndarray]:
        """Validate product IDs and their corresponding embeddings."""
        product_ids = [
            IndexManager._parse_uuid(product_id, "product ID")
            for product_id in product_ids
        ]

        if not product_ids:
            raise ValueError("At least one product ID is required.")

        if len(set(product_ids)) != len(product_ids):
            raise ValueError("Duplicate product UUIDs are not allowed.")

        embeddings = np.asarray(embeddings, dtype=np.float32)

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be two-dimensional.")

        if len(product_ids) != len(embeddings):
            raise ValueError(
                "Product IDs and embeddings must have equal lengths."
            )

        if not np.isfinite(embeddings).all():
            raise ValueError("Embeddings contain invalid numeric values.")

        return product_ids, embeddings

    def add_products(
        self,
        tenant_id: UUID | str,
        product_ids: Sequence[UUID | str],
        embeddings: np.ndarray,
    ) -> None:
        """Add new products to a tenant's index."""
        tenant_id = self._parse_uuid(tenant_id, "tenant ID")

        product_ids, embeddings = self._validate_product_batch(
            product_ids,
            embeddings,
        )

        tenant_lock = self._get_tenant_lock(tenant_id)

        with tenant_lock:
            with self._lock:
                tenant_index = self._get_or_create_index(tenant_id)

            existing_products = set(product_ids).intersection(
                tenant_index.product_to_vector_id
            )

            if existing_products:
                raise ValueError(
                    f"Products already indexed: {existing_products}"
                )

            max_id = np.iinfo(np.int64).max

            if (
                tenant_index.next_vector_id + len(product_ids) - 1
                > max_id
            ):
                raise OverflowError("FAISS vector ID limit exceeded.")

            vector_ids = np.arange(
                tenant_index.next_vector_id,
                tenant_index.next_vector_id + len(product_ids),
                dtype=np.int64,
            )

            tenant_index.store.add(embeddings, vector_ids)

            for product_id, vector_id in zip(product_ids, vector_ids):
                vector_id = int(vector_id)

                tenant_index.product_to_vector_id[product_id] = vector_id
                tenant_index.vector_to_product_id[vector_id] = product_id

            tenant_index.next_vector_id += len(product_ids)
            tenant_index.generation = None

    def upsert_products(
        self,
        tenant_id: UUID | str,
        product_ids: Sequence[UUID | str],
        embeddings: np.ndarray,
    ) -> None:
        """
        Insert new products or replace existing product embeddings.

        Existing products receive new FAISS vector IDs.
        All embeddings are validated before modifying the current index.
        """
        tenant_id = self._parse_uuid(tenant_id, "tenant ID")

        product_ids, embeddings = self._validate_product_batch(
            product_ids,
            embeddings,
        )

        validation_store = FaissStore(dimension=self.dimension)

        validation_store.add(
            embeddings,
            np.arange(len(product_ids), dtype=np.int64),
        )

        tenant_lock = self._get_tenant_lock(tenant_id)

        with tenant_lock:
            with self._lock:
                tenant_index = self._get_or_create_index(tenant_id)

            max_id = np.iinfo(np.int64).max

            if (
                tenant_index.next_vector_id + len(product_ids) - 1
                > max_id
            ):
                raise OverflowError("FAISS vector ID limit exceeded.")

            new_vector_ids = np.arange(
                tenant_index.next_vector_id,
                tenant_index.next_vector_id + len(product_ids),
                dtype=np.int64,
            )

            existing_vector_ids = [
                tenant_index.product_to_vector_id[product_id]
                for product_id in product_ids
                if product_id in tenant_index.product_to_vector_id
            ]

            tenant_index.store.add(
                embeddings,
                new_vector_ids,
            )

            try:
                if existing_vector_ids:
                    removed = tenant_index.store.remove(
                        np.asarray(
                            existing_vector_ids,
                            dtype=np.int64,
                        )
                    )

                    if removed != len(existing_vector_ids):
                        raise RuntimeError(
                            "FAISS removal count does not match "
                            "existing product mappings."
                        )

            except Exception:
                rollback_removed = tenant_index.store.remove(
                    new_vector_ids
                )

                if rollback_removed != len(new_vector_ids):
                    raise RuntimeError(
                        "Failed to roll back newly inserted vectors."
                    )

                raise

            for product_id in product_ids:
                old_vector_id = tenant_index.product_to_vector_id.get(
                    product_id
                )

                if old_vector_id is not None:
                    tenant_index.vector_to_product_id.pop(old_vector_id)

            for product_id, vector_id in zip(
                product_ids,
                new_vector_ids,
            ):
                vector_id = int(vector_id)

                tenant_index.product_to_vector_id[product_id] = vector_id
                tenant_index.vector_to_product_id[vector_id] = product_id

            tenant_index.next_vector_id += len(product_ids)
            tenant_index.generation = None


    def replace_tenant_index(
        self,
        tenant_id: UUID | str,
        product_ids: Sequence[UUID | str],
        embeddings: np.ndarray,
    ) -> Path:
        """Build and persist a complete replacement tenant index."""
        tenant_id = self._parse_uuid(tenant_id, "tenant ID")

        product_ids = [
            self._parse_uuid(product_id, "product ID")
            for product_id in product_ids
        ]

        if len(set(product_ids)) != len(product_ids):
            raise ValueError("Duplicate product UUIDs are not allowed.")

        embeddings = np.asarray(embeddings, dtype=np.float32)

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be two-dimensional.")

        if embeddings.shape != (len(product_ids), self.dimension):
            raise ValueError(
                f"Expected embeddings with shape "
                f"({len(product_ids)}, {self.dimension}), "
                f"got {embeddings.shape}."
            )

        if not np.isfinite(embeddings).all():
            raise ValueError("Embeddings contain invalid numeric values.")

        # Build the replacement before acquiring the tenant lock.
        replacement_store = FaissStore(dimension=self.dimension)

        vector_ids = np.arange(
            1,
            len(product_ids) + 1,
            dtype=np.int64,
        )

        if product_ids:
            replacement_store.add(embeddings, vector_ids)

        replacement_index = TenantIndex(
            store=replacement_store,
            product_to_vector_id={
                product_id: int(vector_id)
                for product_id, vector_id in zip(product_ids, vector_ids)
            },
            vector_to_product_id={
                int(vector_id): product_id
                for product_id, vector_id in zip(product_ids, vector_ids)
            },
            next_vector_id=len(product_ids) + 1,
        )

        tenant_lock = self._get_tenant_lock(tenant_id)

        with tenant_lock:
            with self._lock:
                previous_index = self._tenant_indexes.get(tenant_id)

                # Temporarily install the replacement.
                # The tenant lock prevents other tenant operations
                # from observing it until persistence succeeds.
                self._tenant_indexes[tenant_id] = replacement_index

            try:
                # Use the public method so existing save behavior,
                # overrides, and failure handling remain compatible.
                snapshot_path = self.save_tenant(tenant_id)

            except Exception:
                # Restore the previous index if persistence fails.
                with self._lock:
                    if previous_index is None:
                        self._tenant_indexes.pop(tenant_id, None)
                    else:
                        self._tenant_indexes[tenant_id] = previous_index

                raise

            return snapshot_path


    def search(
        self,
        tenant_id: UUID | str,
        query_embeddings: np.ndarray,
        k: int = 10,
    ) -> list[list[tuple[UUID, float]]]:
        """Search only the selected tenant's index."""
        tenant_id = self._parse_uuid(tenant_id, "tenant ID")
        tenant_lock = self._get_tenant_lock(tenant_id)

        with tenant_lock:
            with self._lock:
                tenant_index = self._tenant_indexes.get(tenant_id)

            if tenant_index is None:
                raise KeyError(
                    f"No index is loaded for tenant {tenant_id}."
                )

            if tenant_index.store.ntotal == 0:
                return []

            scores, vector_ids = tenant_index.store.search(
                query_embeddings,
                k,
            )

            results = []

            for query_scores, query_ids in zip(scores, vector_ids):
                query_results = []

                for score, vector_id in zip(query_scores, query_ids):
                    if vector_id == -1:
                        continue

                    product_id = tenant_index.vector_to_product_id.get(
                        int(vector_id)
                    )

                    if product_id is None:
                        raise RuntimeError(
                            f"Missing product mapping for vector ID "
                            f"{vector_id}."
                        )

                    query_results.append((product_id, float(score)))

                results.append(query_results)

            return results

    def remove_products(
        self,
        tenant_id: UUID | str,
        product_ids: Sequence[UUID | str],
    ) -> int:
        """Remove products from a tenant's index."""
        tenant_id = self._parse_uuid(tenant_id, "tenant ID")

        product_ids = [
            self._parse_uuid(product_id, "product ID")
            for product_id in product_ids
        ]

        if len(set(product_ids)) != len(product_ids):
            raise ValueError("Duplicate product UUIDs are not allowed.")

        tenant_lock = self._get_tenant_lock(tenant_id)

        with tenant_lock:
            with self._lock:
                tenant_index = self._tenant_indexes.get(tenant_id)

            if tenant_index is None:
                raise KeyError(
                    f"No index is loaded for tenant {tenant_id}."
                )

            existing_products = [
                product_id
                for product_id in product_ids
                if product_id in tenant_index.product_to_vector_id
            ]

            vector_ids = [
                tenant_index.product_to_vector_id[product_id]
                for product_id in existing_products
            ]

            if not vector_ids:
                return 0

            removed = tenant_index.store.remove(
                np.asarray(vector_ids, dtype=np.int64)
            )

            if removed != len(vector_ids):
                raise RuntimeError(
                    "FAISS removal count does not match product mappings."
                )

            for product_id, vector_id in zip(
                existing_products,
                vector_ids,
            ):
                tenant_index.product_to_vector_id.pop(product_id)
                tenant_index.vector_to_product_id.pop(vector_id)

            tenant_index.generation = None

            return removed

    def save_tenant(self, tenant_id: UUID | str) -> Path:
        """Persist a tenant index using validated filesystem paths."""
        tenant_id = self._parse_uuid(tenant_id, "tenant ID")
        tenant_lock = self._get_tenant_lock(tenant_id)

        with tenant_lock:
            with self._lock:
                tenant_index = self._tenant_indexes.get(tenant_id)

            if tenant_index is None:
                raise KeyError(
                    f"No index is loaded for tenant {tenant_id}."
                )

            return self._save_tenant_index(tenant_id, tenant_index)

    def _save_tenant_index(
        self,
        tenant_id: UUID,
        tenant_index: TenantIndex,
    ) -> Path:
        """
        Persist a supplied tenant index.

        The caller must hold that tenant's lock.
        The completed snapshot is published by atomically replacing
        the tenant manifest.
        """
        tenant_dir = self._storage_paths.tenant_directory(
            tenant_id,
            create=True,
        )

        generation = uuid4().hex

        temporary_name = f".tmp-{generation}"
        manifest_temp_name = f".manifest-{generation}.tmp"

        temporary_dir = tenant_dir / temporary_name
        snapshot_dir = tenant_dir / generation

        try:
            temporary_dir = self._storage_paths.validate_directory(
                tenant_dir,
                temporary_dir,
                create=True,
            )

            index_path = self._storage_paths.file_path(
                temporary_dir,
                "index.faiss",
            )

            tenant_index.store.save(index_path)

            mapping = {
                "tenant_id": str(tenant_id),
                "dimension": self.dimension,
                "next_vector_id": tenant_index.next_vector_id,
                "products": [
                    {
                        "product_id": str(product_id),
                        "vector_id": vector_id,
                    }
                    for product_id, vector_id in sorted(
                        tenant_index.product_to_vector_id.items(),
                        key=lambda item: item[1],
                    )
                ],
            }

            mapping_path = self._storage_paths.file_path(
                temporary_dir,
                "mapping.json",
            )

            mapping_path.write_text(
                json.dumps(mapping, indent=2),
                encoding="utf-8",
            )

            temporary_dir = self._storage_paths.validate_directory(
                tenant_dir,
                temporary_dir,
            )

            snapshot_dir = self._storage_paths.generation_directory(
                tenant_id,
                generation,
            )

            temporary_dir.rename(snapshot_dir)

            snapshot_dir = self._storage_paths.generation_directory(
                tenant_id,
                generation,
            )

            manifest = {
                "tenant_id": str(tenant_id),
                "generation": generation,
            }

            manifest_temp = self._storage_paths.file_path(
                tenant_dir,
                manifest_temp_name,
            )

            manifest_temp.write_text(
                json.dumps(manifest, indent=2),
                encoding="utf-8",
            )

            manifest_temp = self._storage_paths.file_path(
                tenant_dir,
                manifest_temp_name,
                require_exists=True,
            )

            manifest_path = self._storage_paths.file_path(
                tenant_dir,
                "manifest.json",
            )

            os.replace(manifest_temp, manifest_path)

        except Exception:
            # Remove only directories that still validate as direct
            # children of this tenant's validated storage directory.
            for candidate in (temporary_dir, snapshot_dir):
                try:
                    safe_candidate = self._storage_paths.validate_directory(
                        tenant_dir,
                        candidate,
                    )

                    if safe_candidate.exists():
                        shutil.rmtree(
                            safe_candidate,
                            ignore_errors=True,
                        )

                except (OSError, UnsafeStoragePathError):
                    pass

            try:
                safe_manifest_temp = self._storage_paths.file_path(
                    tenant_dir,
                    manifest_temp_name,
                )

                safe_manifest_temp.unlink(missing_ok=True)

            except (OSError, UnsafeStoragePathError):
                pass

            raise

        tenant_index.generation = generation

        return snapshot_dir

    def _read_published_generation(self, tenant_id: UUID) -> str:
        """Read and validate the generation currently published."""
        tenant_dir = self._storage_paths.tenant_directory(tenant_id)

        if not tenant_dir.is_dir():
            raise FileNotFoundError(
                f"No saved index exists for tenant {tenant_id}."
            )

        manifest_path = self._storage_paths.file_path(
            tenant_dir,
            "manifest.json",
            require_exists=True,
        )

        try:
            manifest = json.loads(
                manifest_path.read_text(encoding="utf-8")
            )

            if not isinstance(manifest, dict):
                raise ValueError("Invalid tenant index metadata.")

            if manifest.get("tenant_id") != str(tenant_id):
                raise ValueError(
                    "Tenant ID in manifest does not match."
                )

            generation = UUID(
                str(manifest["generation"])
            ).hex

        except (KeyError, json.JSONDecodeError) as exc:
            raise ValueError(
                "Invalid tenant index metadata."
            ) from exc

        return generation

    def _load_tenant_snapshot(
        self,
        tenant_id: UUID,
    ) -> TenantIndex:
        """
        Read and validate a published snapshot without changing
        the manager's active in-memory index.
        """
        generation = self._read_published_generation(tenant_id)

        snapshot_dir = self._storage_paths.generation_directory(
            tenant_id,
            generation,
        )

        mapping_path = self._storage_paths.file_path(
            snapshot_dir,
            "mapping.json",
            require_exists=True,
        )

        index_path = self._storage_paths.file_path(
            snapshot_dir,
            "index.faiss",
            require_exists=True,
        )

        try:
            mapping = json.loads(
                mapping_path.read_text(encoding="utf-8")
            )
        except json.JSONDecodeError as exc:
            raise ValueError(
                "Invalid tenant index metadata."
            ) from exc

        if not isinstance(mapping, dict):
            raise ValueError("Invalid tenant index metadata.")

        if mapping.get("tenant_id") != str(tenant_id):
            raise ValueError(
                "Tenant ID in product mapping does not match."
            )

        if mapping.get("dimension") != self.dimension:
            raise ValueError(
                "Saved index dimension does not match configuration."
            )

        product_to_vector_id = {}
        vector_to_product_id = {}

        for record in mapping.get("products", []):
            if not isinstance(record, dict):
                raise ValueError("Invalid saved product mapping.")

            product_id = self._parse_uuid(
                record["product_id"],
                "product ID",
            )

            vector_id = record["vector_id"]

            if (
                not isinstance(vector_id, int)
                or isinstance(vector_id, bool)
                or vector_id < 0
            ):
                raise ValueError("Invalid saved vector ID.")

            if product_id in product_to_vector_id:
                raise ValueError("Duplicate saved product UUID.")

            if vector_id in vector_to_product_id:
                raise ValueError("Duplicate saved vector ID.")

            product_to_vector_id[product_id] = vector_id
            vector_to_product_id[vector_id] = product_id

        next_vector_id = mapping.get("next_vector_id")

        if (
            not isinstance(next_vector_id, int)
            or isinstance(next_vector_id, bool)
            or next_vector_id < 1
        ):
            raise ValueError("Invalid next vector ID.")

        if vector_to_product_id and (
            next_vector_id <= max(vector_to_product_id)
        ):
            raise ValueError("Invalid next vector ID sequence.")

        store = FaissStore.load(
            index_path,
            expected_dimension=self.dimension,
        )

        if store.ntotal != len(product_to_vector_id):
            raise ValueError(
                "FAISS index and product mapping counts differ."
            )

        if store.vector_ids != frozenset(vector_to_product_id):
            raise ValueError(
                "FAISS index and product mapping IDs differ"
            )

        return TenantIndex(
            store=store,
            product_to_vector_id=product_to_vector_id,
            vector_to_product_id=vector_to_product_id,
            next_vector_id=next_vector_id,
            generation=generation,
        )

    def load_tenant(self, tenant_id: UUID | str) -> None:
        """Load a tenant index and its UUID mapping from disk."""
        tenant_id = self._parse_uuid(tenant_id, "tenant ID")
        tenant_lock = self._get_tenant_lock(tenant_id)

        with tenant_lock:
            with self._lock:
                if tenant_id in self._tenant_indexes:
                    raise ValueError(
                        "Tenant index is already loaded."
                    )

            # Filesystem work occurs without the manager lock.
            tenant_index = self._load_tenant_snapshot(tenant_id)

            with self._lock:
                self._tenant_indexes[tenant_id] = tenant_index

    def refresh_tenant(self, tenant_id: UUID | str) -> bool:
        """
        Refresh a tenant's in-memory index from its published snapshot.

        The caller must hold the existing PostgreSQL transaction-scoped
        tenant advisory lock for the duration of this operation.

        The previous in-memory index is retained if loading or validating
        the new snapshot fails.
        """
        tenant_id = self._parse_uuid(tenant_id, "tenant ID")
        tenant_lock = self._get_tenant_lock(tenant_id)

        with tenant_lock:
            published_generation = self._read_published_generation(
                tenant_id
            )

            with self._lock:
                current_index = self._tenant_indexes.get(tenant_id)

            if (
                current_index is not None
                and current_index.generation == published_generation
            ):
                return False

            # Load and validate without holding the manager lock.
            replacement_index = self._load_tenant_snapshot(tenant_id)

            if replacement_index.generation != published_generation:
                raise RuntimeError(
                    "Published tenant index generation changed "
                    "during refresh. Retry while holding the tenant lock."
                )

            with self._lock:
                self._tenant_indexes[tenant_id] = replacement_index

            return True

    def unload_tenant(self, tenant_id: UUID | str) -> None:
        """Remove a tenant's index from memory without deleting files."""
        tenant_id = self._parse_uuid(tenant_id, "tenant ID")
        tenant_lock = self._get_tenant_lock(tenant_id)

        with tenant_lock:
            with self._lock:
                if tenant_id not in self._tenant_indexes:
                    raise KeyError(
                        f"No index is loaded for tenant {tenant_id}."
                    )

                del self._tenant_indexes[tenant_id]
