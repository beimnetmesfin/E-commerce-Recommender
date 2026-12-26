from concurrent.futures import ThreadPoolExecutor
from threading import Event
from uuid import uuid4

import numpy as np

from bamo.ml.vector_store.index_manager import IndexManager


def test_saving_one_tenant_does_not_block_another_tenant_search(
    tmp_path,
    monkeypatch,
):
    manager = IndexManager(dimension=3, storage_dir=tmp_path)

    tenant_a = uuid4()
    tenant_b = uuid4()
    product_a = uuid4()
    product_b = uuid4()

    manager.add_products(
        tenant_a,
        [product_a],
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
    )
    manager.add_products(
        tenant_b,
        [product_b],
        np.array([[0.0, 1.0, 0.0]], dtype=np.float32),
    )

    save_entered = Event()
    release_save = Event()
    search_started = Event()
    search_finished = Event()

    tenant_store = manager._tenant_indexes[tenant_a].store
    original_save = tenant_store.save

    def paused_save(path):
        save_entered.set()

        if not release_save.wait(timeout=10):
            raise TimeoutError("Test did not release the paused save.")

        return original_save(path)

    monkeypatch.setattr(tenant_store, "save", paused_save)

    def search_tenant_b():
        search_started.set()

        result = manager.search(
            tenant_b,
            np.array([0.0, 1.0, 0.0], dtype=np.float32),
            k=1,
        )

        search_finished.set()
        return result

    with ThreadPoolExecutor(max_workers=2) as executor:
        save_future = executor.submit(manager.save_tenant, tenant_a)

        try:
            assert save_entered.wait(timeout=5), (
                "Tenant A save did not reach the controlled pause."
            )

            search_future = executor.submit(search_tenant_b)

            assert search_started.wait(timeout=5), (
                "Tenant B search did not start."
            )

            search_completed_while_save_paused = (
                search_finished.wait(timeout=0.5)
            )
        finally:
            release_save.set()

        save_future.result(timeout=10)
        search_result = search_future.result(timeout=10)

    assert search_completed_while_save_paused, (
        "Tenant B search was blocked by Tenant A's save."
    )
    assert search_result[0][0][0] == product_b


def test_saving_a_tenant_serializes_searches_for_that_tenant(
    tmp_path,
    monkeypatch,
):
    manager = IndexManager(dimension=3, storage_dir=tmp_path)

    tenant_id = uuid4()
    product_id = uuid4()

    manager.add_products(
        tenant_id,
        [product_id],
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
    )

    save_entered = Event()
    release_save = Event()
    search_started = Event()
    search_finished = Event()

    tenant_store = manager._tenant_indexes[tenant_id].store
    original_save = tenant_store.save

    def paused_save(path):
        save_entered.set()

        if not release_save.wait(timeout=10):
            raise TimeoutError("Test did not release the paused save.")

        return original_save(path)

    monkeypatch.setattr(tenant_store, "save", paused_save)

    def search_same_tenant():
        search_started.set()

        result = manager.search(
            tenant_id,
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
            k=1,
        )

        search_finished.set()
        return result

    with ThreadPoolExecutor(max_workers=2) as executor:
        save_future = executor.submit(manager.save_tenant, tenant_id)

        try:
            assert save_entered.wait(timeout=5), (
                "Tenant save did not reach the controlled pause."
            )

            search_future = executor.submit(search_same_tenant)

            assert search_started.wait(timeout=5), (
                "Same-tenant search did not start."
            )

            search_completed_while_save_paused = (
                search_finished.wait(timeout=0.5)
            )
        finally:
            release_save.set()

        save_future.result(timeout=10)
        search_result = search_future.result(timeout=10)

    assert not search_completed_while_save_paused, (
        "Same-tenant search ran while its index was being saved."
    )
    assert search_result[0][0][0] == product_id
