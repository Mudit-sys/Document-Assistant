"""ASGI upload body-limit middleware tests."""

import asyncio

from app.upload_limit import UploadBodyLimitMiddleware


class DummyApp:
    async def __call__(self, scope, receive, send):
        while True:
            message = await receive()
            if not message.get("more_body"):
                break


def _run(scope, messages):
    sent = []

    async def receive():
        return messages.pop(0)

    async def send(message):
        sent.append(message)

    middleware = UploadBodyLimitMiddleware(DummyApp(), max_bytes=10)
    asyncio.run(middleware(scope, receive, send))
    return sent


def test_content_length_over_limit_is_rejected_before_body_read():
    sent = _run(
        {
            "type": "http",
            "method": "POST",
            "path": "/api/upload",
            "headers": [(b"content-length", b"100")],
        },
        [],
    )
    assert sent[0]["status"] == 413


def test_chunked_body_over_limit_is_rejected():
    sent = _run(
        {
            "type": "http",
            "method": "POST",
            "path": "/api/upload",
            "headers": [],
        },
        [{"type": "http.request", "body": b"x" * 11, "more_body": False}],
    )
    assert sent[0]["status"] == 413


def test_small_upload_passes_through():
    sent = _run(
        {
            "type": "http",
            "method": "POST",
            "path": "/api/upload",
            "headers": [],
        },
        [{"type": "http.request", "body": b"x" * 5, "more_body": False}],
    )
    assert sent == []