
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


@dataclass
class TenantIndex:
    """In-memory index and product ID mappings for one tenant."""

    store: FaissStore
    product_to_vector_id: dict[UUID, int] = field(default_factory=dict)
    vector_to_product_id: dict[int, UUID] = field(default_factory=dict)
    next_vector_id: int = 1


class IndexManager:
    """
    Manage isolated FAISS indexes for multiple BAMO tenants.

    Each tenant receives an independent FAISS index.

    Product UUIDs are mapped to integer IDs because FAISS uses
    integer identifiers for indexed vectors.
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

        self._tenant_indexes: dict[UUID, TenantIndex] = {}
        self._lock = RLock()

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
        """Get an existing tenant index or create a new one."""

        if tenant_id not in self._tenant_indexes:
            self._tenant_indexes[tenant_id] = TenantIndex(
                store=FaissStore(dimension=self.dimension)
            )

        return self._tenant_indexes[tenant_id]

    def is_tenant_loaded(self, tenant_id: UUID | str) -> bool:
        """Check whether a tenant index is loaded in memory."""

        tenant_id = self._parse_uuid(tenant_id, "tenant ID")

        with self._lock:
            return tenant_id in self._tenant_indexes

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
        """
        Add new products to a tenant's index.

        Duplicate product UUIDs are rejected.
        """

        tenant_id = self._parse_uuid(tenant_id, "tenant ID")

        product_ids, embeddings = self._validate_product_batch(
            product_ids,
            embeddings,
        )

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
        The manager lock prevents searches from observing intermediate
        mapping changes within this process.
        """

        tenant_id = self._parse_uuid(tenant_id, "tenant ID")

        product_ids, embeddings = self._validate_product_batch(
            product_ids,
            embeddings,
        )

        # Validate vector dimensions, zero vectors, and normalization
        # before modifying the existing tenant index.
        validation_store = FaissStore(dimension=self.dimension)

        validation_store.add(
            embeddings,
            np.arange(len(product_ids), dtype=np.int64),
        )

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

            # Insert replacement vectors before removing existing ones.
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
                # Remove newly inserted vectors if replacement fails.
                rollback_removed = tenant_index.store.remove(
                    new_vector_ids
                )

                if rollback_removed != len(new_vector_ids):
                    raise RuntimeError(
                        "Failed to roll back newly inserted vectors."
                    )

                raise

            # Remove old mappings after successful vector replacement.
            for product_id in product_ids:
                old_vector_id = tenant_index.product_to_vector_id.get(
                    product_id
                )

                if old_vector_id is not None:
                    tenant_index.vector_to_product_id.pop(old_vector_id)

            # Publish the new product-to-vector mappings.
            for product_id, vector_id in zip(
                product_ids,
                new_vector_ids,
            ):
                vector_id = int(vector_id)

                tenant_index.product_to_vector_id[product_id] = vector_id
                tenant_index.vector_to_product_id[vector_id] = product_id

            tenant_index.next_vector_id += len(product_ids)

    def search(
        self,
        tenant_id: UUID | str,
        query_embeddings: np.ndarray,
        k: int = 10,
    ) -> list[list[tuple[UUID, float]]]:
        """
        Search only the selected tenant's index.

        Returns:
            A list per query, containing (product UUID, similarity score).
        """

        tenant_id = self._parse_uuid(tenant_id, "tenant ID")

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

                    query_results.append(
                        (product_id, float(score))
                    )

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

            return removed

    def save_tenant(self, tenant_id: UUID | str) -> Path:
        """
        Persist a tenant index and its UUID mapping.

        A new snapshot is created first. The manifest is then
        atomically updated to publish the completed snapshot.
        """

        tenant_id = self._parse_uuid(tenant_id, "tenant ID")

        with self._lock:
            tenant_index = self._tenant_indexes.get(tenant_id)

            if tenant_index is None:
                raise KeyError(
                    f"No index is loaded for tenant {tenant_id}."
                )

            tenant_dir = self.storage_dir / str(tenant_id)
            tenant_dir.mkdir(parents=True, exist_ok=True)

            generation = uuid4().hex

            temporary_dir = tenant_dir / f".tmp-{generation}"
            snapshot_dir = tenant_dir / generation

            temporary_dir.mkdir()

            try:
                tenant_index.store.save(
                    temporary_dir / "index.faiss"
                )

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

                mapping_path = temporary_dir / "mapping.json"

                mapping_path.write_text(
                    json.dumps(mapping, indent=2),
                    encoding="utf-8",
                )

                temporary_dir.rename(snapshot_dir)

                manifest = {
                    "tenant_id": str(tenant_id),
                    "generation": generation,
                }

                manifest_temp = (
                    tenant_dir / f".manifest-{generation}.tmp"
                )

                manifest_path = tenant_dir / "manifest.json"

                manifest_temp.write_text(
                    json.dumps(manifest, indent=2),
                    encoding="utf-8",
                )

                os.replace(manifest_temp, manifest_path)

            except Exception:
                if temporary_dir.exists():
                    shutil.rmtree(temporary_dir)

                raise

            return snapshot_dir

    def load_tenant(self, tenant_id: UUID | str) -> None:
        """Load a tenant index and its UUID mapping from disk."""

        tenant_id = self._parse_uuid(tenant_id, "tenant ID")

        with self._lock:
            if tenant_id in self._tenant_indexes:
                raise ValueError(
                    "Tenant index is already loaded."
                )

            tenant_dir = self.storage_dir / str(tenant_id)
            manifest_path = tenant_dir / "manifest.json"

            if not manifest_path.is_file():
                raise FileNotFoundError(
                    f"No saved index exists for tenant {tenant_id}."
                )

            try:
                manifest = json.loads(
                    manifest_path.read_text(encoding="utf-8")
                )

                if manifest.get("tenant_id") != str(tenant_id):
                    raise ValueError(
                        "Tenant ID in manifest does not match."
                    )

                generation = UUID(
                    str(manifest["generation"])
                ).hex

                snapshot_dir = tenant_dir / generation

                mapping = json.loads(
                    (snapshot_dir / "mapping.json").read_text(
                        encoding="utf-8"
                    )
                )

            except (KeyError, json.JSONDecodeError) as exc:
                raise ValueError(
                    "Invalid tenant index metadata."
                ) from exc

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
                snapshot_dir / "index.faiss",
                expected_dimension=self.dimension,
            )

            if store.ntotal != len(product_to_vector_id):
                raise ValueError(
                    "FAISS index and product mapping counts differ."
                )

            self._tenant_indexes[tenant_id] = TenantIndex(
                store=store,
                product_to_vector_id=product_to_vector_id,
                vector_to_product_id=vector_to_product_id,
                next_vector_id=next_vector_id,
            )

    def unload_tenant(self, tenant_id: UUID | str) -> None:
        """Remove a tenant's index from memory without deleting files."""

        tenant_id = self._parse_uuid(tenant_id, "tenant ID")

        with self._lock:
            if tenant_id not in self._tenant_indexes:
                raise KeyError(
                    f"No index is loaded for tenant {tenant_id}."
                )

            del self._tenant_indexes[tenant_id]
