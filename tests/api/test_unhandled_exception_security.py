import logging

from fastapi.testclient import TestClient

import bamo.main as main


def test_unhandled_exception_returns_generic_500_with_security_headers(
    caplog,
):
    secret_error_message = "INTERNAL_DATABASE_PASSWORD_LEAK_TEST"

    def raise_unexpected_error():
        raise RuntimeError(secret_error_message)

    test_path = "/__security_test/unhandled-exception"

    main.app.add_api_route(
        test_path,
        raise_unexpected_error,
        methods=["GET"],
        include_in_schema=False,
    )

    try:
        with caplog.at_level(
            logging.ERROR,
            logger=main.logger.name,
        ):
            with TestClient(
                main.app,
                raise_server_exceptions=False,
            ) as client:
                response = client.get(test_path)
    finally:
        main.app.router.routes[:] = [
            route
            for route in main.app.router.routes
            if getattr(route, "path", None) != test_path
        ]

    assert main.app.debug is False
    assert response.status_code == 500

    # Internal exception details must never reach the HTTP response.
    assert secret_error_message not in response.text
    assert "RuntimeError" not in response.text
    assert "Traceback" not in response.text

    # Internal exception details must never reach application logs.
    assert secret_error_message not in caplog.text
    assert "RuntimeError" in caplog.text
    assert "Traceback" not in caplog.text

    exception_records = [
        record
        for record in caplog.records
        if record.name == main.logger.name
        and "Unhandled application exception" in record.getMessage()
    ]

    assert len(exception_records) == 1
    assert exception_records[0].exc_info is None

    # Security headers must also be present on unexpected errors.
    expected_headers = {
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "strict-origin-when-cross-origin",
        "Content-Security-Policy": (
            "default-src 'none'; frame-ancestors 'none'"
        ),
        "Cache-Control": "no-store",
    }

    for name, expected_value in expected_headers.items():
        assert response.headers.get(name) == expected_value
