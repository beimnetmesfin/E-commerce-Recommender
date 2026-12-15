
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

import bamo.main as main


DOCUMENTATION_PATHS = [
    "/docs",
    "/redoc",
    "/openapi.json",
    "/docs/oauth2-redirect",
]


EXPECTED_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Content-Security-Policy": (
        "default-src 'none'; frame-ancestors 'none'"
    ),
    "Cache-Control": "no-store",
}


def assert_security_headers(response):
    for name, expected_value in EXPECTED_SECURITY_HEADERS.items():
        assert response.headers.get(name) == expected_value


def set_application_environment(client, environment):
    """Replace immutable settings with an environment-specific copy."""

    allowed_hosts = (
        ("testserver",)
        if environment == "production"
        else client.app.state.settings.allowed_hosts
    )

    client.app.state.settings = replace(
        client.app.state.settings,
        app_env=environment,
        allowed_hosts=allowed_hosts,
    )

@pytest.mark.parametrize("environment", ["development", "test"])
def test_api_documentation_is_available_outside_production(
    environment,
):
    with TestClient(main.app) as client:
        set_application_environment(client, environment)

        for path in DOCUMENTATION_PATHS:
            response = client.get(path)

            assert response.status_code == 200, (
                f"{path} should be available in {environment}"
            )


@pytest.mark.parametrize("path", DOCUMENTATION_PATHS)
def test_api_documentation_is_hidden_in_production(path):
    with TestClient(main.app) as client:
        set_application_environment(client, "production")

        response = client.get(path)

    assert response.status_code == 404
    assert response.json() == {"detail": "Not Found"}
    assert_security_headers(response)


def test_production_documentation_restriction_does_not_disable_api():
    with TestClient(main.app) as client:
        set_application_environment(client, "production")

        health_response = client.get("/health")
        authentication_response = client.get("/api/v1/auth/me")

    assert health_response.status_code == 200
    assert authentication_response.status_code == 401
    assert_security_headers(health_response)
    assert_security_headers(authentication_response)

