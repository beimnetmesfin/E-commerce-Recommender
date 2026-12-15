
from starlette.responses import JSONResponse


MAX_REQUEST_BODY_BYTES = 1024 * 1024
MAX_REQUEST_BODY_CHUNKS = 4096


class RequestBodyLimitMiddleware:
    """Bound request-body bytes, message count, and buffering memory."""

    def __init__(
        self,
        app,
        max_body_size: int = MAX_REQUEST_BODY_BYTES,
        max_body_chunks: int = MAX_REQUEST_BODY_CHUNKS,
    ):
        if max_body_size <= 0:
            raise ValueError("max_body_size must be greater than zero.")

        if max_body_chunks <= 0:
            raise ValueError("max_body_chunks must be greater than zero.")

        self.app = app
        self.max_body_size = max_body_size
        self.max_body_chunks = max_body_chunks

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        content_lengths = [
            value
            for name, value in scope.get("headers", [])
            if name.lower() == b"content-length"
        ]

        if len(content_lengths) > 1:
            await self._reject(
                scope,
                receive,
                send,
                status_code=400,
                detail="Invalid Content-Length header.",
            )
            return

        if content_lengths:
            raw_length = content_lengths[0]

            if not raw_length or not raw_length.isdigit():
                await self._reject(
                    scope,
                    receive,
                    send,
                    status_code=400,
                    detail="Invalid Content-Length header.",
                )
                return

            normalized_length = raw_length.lstrip(b"0") or b"0"
            maximum_length = str(self.max_body_size).encode("ascii")

            if len(normalized_length) > len(maximum_length):
                await self._reject(
                    scope,
                    receive,
                    send,
                    status_code=413,
                    detail="Request body too large.",
                )
                return

            if (
                len(normalized_length) == len(maximum_length)
                and normalized_length > maximum_length
            ):
                await self._reject(
                    scope,
                    receive,
                    send,
                    status_code=413,
                    detail="Request body too large.",
                )
                return

        body = bytearray()
        chunk_count = 0
        buffered_message = None
        terminal_message = None
        body_complete = False

        while True:
            message = await receive()

            if message["type"] == "http.disconnect":
                terminal_message = message
                break

            if message["type"] != "http.request":
                terminal_message = message
                break

            chunk_count += 1

            if chunk_count > self.max_body_chunks:
                await self._reject(
                    scope,
                    receive,
                    send,
                    status_code=400,
                    detail="Too many request body chunks.",
                )
                return

            chunk = message.get("body", b"")

            if len(body) + len(chunk) > self.max_body_size:
                await self._reject(
                    scope,
                    receive,
                    send,
                    status_code=413,
                    detail="Request body too large.",
                )
                return

            body.extend(chunk)

            if not message.get("more_body", False):
                body_complete = True
                break

        if chunk_count:
            buffered_message = {
                "type": "http.request",
                "body": bytes(body),
                "more_body": not body_complete,
            }

        message_index = 0

        async def replay_receive():
            nonlocal message_index

            if message_index == 0 and buffered_message is not None:
                message_index += 1
                return buffered_message

            if message_index <= 1 and terminal_message is not None:
                message_index += 1
                return terminal_message

            return await receive()

        await self.app(scope, replay_receive, send)

    @staticmethod
    async def _reject(
        scope,
        receive,
        send,
        *,
        status_code: int,
        detail: str,
    ):
        response = JSONResponse(
            status_code=status_code,
            content={"detail": detail},
        )

        await response(scope, receive, send)
