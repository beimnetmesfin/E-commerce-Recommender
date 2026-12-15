
import pytest

from fastapi.testclient import TestClient

from bamo.main import app


TEST_ADMIN_TOKEN = "test-admin-token-12345678901234567890"


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def admin_headers(monkeypatch):
    monkeypatch.setenv(
        "ADMIN_API_TOKEN",
        TEST_ADMIN_TOKEN,
    )

    return {
        "Authorization": f"Bearer {TEST_ADMIN_TOKEN}"
    }


def test_metrics_endpoint_rejects_missing_admin_token(client):
    response = client.get("/api/v1/admin/metrics")

    assert response.status_code == 401


def test_metrics_endpoint_rejects_invalid_admin_token(
    client,
    monkeypatch,
):
    monkeypatch.setenv(
        "ADMIN_API_TOKEN",
        TEST_ADMIN_TOKEN,
    )

    response = client.get(
        "/api/v1/admin/metrics",
        headers={
            "Authorization": "Bearer wrong-token"
        },
    )

    assert response.status_code == 401


def test_metrics_endpoint_returns_metrics_for_admin(
    client,
    admin_headers,
):
    response = client.get(
        "/api/v1/admin/metrics",
        headers=admin_headers,
    )

    assert response.status_code == 200

    data = response.json()

    assert "cache" in data
    assert "counters" in data["cache"]
    assert "hit_ratio" in data["cache"]
    assert "latency" in data["cache"]

    assert data["scope"] == "single_api_worker"

    assert isinstance(data["redis"]["enabled"], bool)
    assert isinstance(data["redis"]["connected"], bool)


def test_metrics_endpoint_reports_cache_activity(
    client,
    admin_headers,
):
    metrics = client.app.state.cache_metrics

    metrics.record_read(
        duration_seconds=0.002,
        outcome="hit",
    )

    metrics.record_read(
        duration_seconds=0.004,
        outcome="miss",
    )

    metrics.record_write(
        duration_seconds=0.003,
        success=True,
    )

    response = client.get(
        "/api/v1/admin/metrics",
        headers=admin_headers,
    )

    assert response.status_code == 200

    cache = response.json()["cache"]

    assert cache["counters"]["hits"] == 1
    assert cache["counters"]["misses"] == 1
    assert cache["counters"]["writes"] == 1

    assert cache["hit_ratio"] == pytest.approx(0.5)

    assert cache["latency"]["read"]["operations"] == 2
    assert cache["latency"]["write"]["operations"] == 1
