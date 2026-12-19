"""ASGI middleware that rejects oversized uploads before multipart parsing."""

import json

from app import config


class UploadTooLarge(Exception):
    pass


class UploadBodyLimitMiddleware:
    def __init__(self, app, max_bytes: int, path: str = "/api/upload"):
        self.app = app
        self.max_bytes = max_bytes
        self.path = path

    async def __call__(self, scope, receive, send):
        if (
            scope.get("type") != "http"
            or scope.get("method") != "POST"
            or scope.get("path") != self.path
        ):
            await self.app(scope, receive, send)
            return

        headers = {
            key.decode("latin-1").lower(): value.decode("latin-1")
            for key, value in scope.get("headers", [])
        }
        content_length = headers.get("content-length")
        if content_length and content_length.isdigit():
            if int(content_length) > self.max_bytes:
                await self._reject(send, headers)
                return

        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise UploadTooLarge()
            return message

        try:
            await self.app(scope, limited_receive, send)
        except UploadTooLarge:
            await self._reject(send, headers)

    async def _reject(self, send, request_headers: dict) -> None:
        body = json.dumps(
            {"detail": f"File exceeds the {config.MAX_UPLOAD_MB} MB upload limit."}
        ).encode("utf-8")
        response_headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
            (b"vary", b"Origin"),
        ]
        origin = request_headers.get("origin", "")
        if origin.rstrip("/") in config.ALLOWED_FRONTEND_ORIGINS:
            response_headers.append(
                (b"access-control-allow-origin", origin.encode("latin-1"))
            )
            response_headers.append(
                (b"access-control-allow-credentials", b"true")
            )
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": response_headers,
            }
        )
        await send({"type": "http.response.body", "body": body})