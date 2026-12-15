import asyncio

from fastapi.testclient import TestClient

import bamo.main as main
from bamo.core.request_size_limit import (
    MAX_REQUEST_BODY_BYTES,
    MAX_REQUEST_BODY_CHUNKS,
    RequestBodyLimitMiddleware,
)


def run_middleware_request(
    chunks,
    headers=None,
    max_body_size=8,
    max_body_chunks=MAX_REQUEST_BODY_CHUNKS,
    disconnect_after_chunks=False,
):
    messages = [
        {
            "type": "http.request",
            "body": chunk,
            "more_body": (
                index < len(chunks) - 1 or disconnect_after_chunks
            ),
        }
        for index, chunk in enumerate(chunks)
    ]

    if not messages:
        messages = [
            {
                "type": "http.request",
                "body": b"",
                "more_body": disconnect_after_chunks,
            }
        ]

    received_messages = list(messages)

    if disconnect_after_chunks:
        received_messages.append({"type": "http.disconnect"})

    sent_messages = []
    application_calls = []
    application_body = bytearray()
    application_disconnects = []

    async def receive():
        if received_messages:
            return received_messages.pop(0)

        return {"type": "http.disconnect"}

    async def send(message):
        sent_messages.append(message)

    async def application(scope, receive, send):
        application_calls.append(True)

        while True:
            message = await receive()

            if message["type"] == "http.disconnect":
                application_disconnects.append(True)
                break

            application_body.extend(message.get("body", b""))

            if not message.get("more_body", False):
                break

        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [],
            }
        )
        await send(
            {
                "type": "http.response.body",
                "body": b"accepted",
                "more_body": False,
            }
        )

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/test",
        "raw_path": b"/test",
        "query_string": b"",
        "root_path": "",
        "headers": headers or [],
        "server": ("testserver", 80),
        "client": ("127.0.0.1", 12345),
    }

    middleware = RequestBodyLimitMiddleware(
        application,
        max_body_size=max_body_size,
        max_body_chunks=max_body_chunks,
    )

    asyncio.run(middleware(scope, receive, send))

    response_start = next(
        message
        for message in sent_messages
        if message["type"] == "http.response.start"
    )

    response_body = b"".join(
        message.get("body", b"")
        for message in sent_messages
        if message["type"] == "http.response.body"
    )

    return {
        "status": response_start["status"],
        "body": response_body,
        "application_called": bool(application_calls),
        "application_body": bytes(application_body),
        "application_received_disconnect": bool(application_disconnects),
    }


def test_request_body_below_limit_is_accepted():
    result = run_middleware_request(
        [b"1234567"],
        headers=[(b"content-length", b"7")],
    )

    assert result["status"] == 200
    assert result["application_called"] is True
    assert result["application_body"] == b"1234567"


def test_request_body_exactly_at_limit_is_accepted():
    result = run_middleware_request(
        [b"12345678"],
        headers=[(b"content-length", b"8")],
    )

    assert result["status"] == 200
    assert result["application_called"] is True
    assert result["application_body"] == b"12345678"


def test_declared_request_body_over_limit_is_rejected_early():
    result = run_middleware_request(
        [b"123456789"],
        headers=[(b"content-length", b"9")],
    )

    assert result["status"] == 413
    assert result["application_called"] is False
    assert b"Request body too large." in result["body"]


def test_actual_request_body_over_limit_without_content_length_is_rejected():
    result = run_middleware_request(
        [b"1234", b"56789"],
    )

    assert result["status"] == 413
    assert result["application_called"] is False


def test_actual_request_body_over_limit_with_false_small_content_length_is_rejected():
    result = run_middleware_request(
        [b"123456789"],
        headers=[(b"content-length", b"3")],
    )

    assert result["status"] == 413
    assert result["application_called"] is False


def test_invalid_content_length_is_rejected():
    result = run_middleware_request(
        [b"123"],
        headers=[(b"content-length", b"invalid")],
    )

    assert result["status"] == 400
    assert result["application_called"] is False
def test_extremely_long_content_length_is_rejected():
    result = run_middleware_request(
        [b"123"],
        headers=[(b"content-length", b"9" * 5000)],
    )
    assert result["status"] == 413
    assert result["application_called"] is False

def test_duplicate_content_length_headers_are_rejected():
    result = run_middleware_request(
        [b"123"],
        headers=[
            (b"content-length", b"3"),
            (b"content-length", b"3"),
        ],
    )

    assert result["status"] == 400
    assert result["application_called"] is False


def test_request_with_many_chunks_at_limit_is_accepted():
    chunks = [b""] * MAX_REQUEST_BODY_CHUNKS

    result = run_middleware_request(chunks)

    assert result["status"] == 200
    assert result["application_called"] is True
    assert result["application_body"] == b""


def test_request_with_too_many_empty_chunks_is_rejected():
    chunks = [b""] * (MAX_REQUEST_BODY_CHUNKS + 1)

    result = run_middleware_request(chunks)

    assert result["status"] == 400
    assert result["application_called"] is False
    assert b"Too many request body chunks." in result["body"]


def test_request_body_is_reconstructed_from_many_chunks():
    chunks = [b"ab", b"", b"cd", b"ef", b""]

    result = run_middleware_request(chunks)

    assert result["status"] == 200
    assert result["application_called"] is True
    assert result["application_body"] == b"abcdef"


def test_client_disconnect_is_forwarded_after_partial_body():
    result = run_middleware_request(
        [b"partial"],
        disconnect_after_chunks=True,
    )

    assert result["status"] == 200
    assert result["application_called"] is True
    assert result["application_body"] == b"partial"
    assert result["application_received_disconnect"] is True


def test_application_rejects_oversized_request_with_security_headers():
    with TestClient(main.app) as client:
        response = client.post(
            "/api/v1/auth/me",
            content=b"x" * (MAX_REQUEST_BODY_BYTES + 1),
            headers={"Content-Type": "application/json"},
        )

    assert response.status_code == 413
    assert response.json() == {
        "detail": "Request body too large."
    }

    expected_headers = {
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "strict-origin-when-cross-origin",
        "Content-Security-Policy": (
            "default-src 'none'; frame-ancestors 'none'"
        ),
        "Cache-Control": "no-store",
    }

    for name, value in expected_headers.items():
        assert response.headers.get(name) == value