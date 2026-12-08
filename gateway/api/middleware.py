"""Pure-ASGI middleware (BaseHTTPMiddleware would wrap streams in an extra task and add overhead)."""

from __future__ import annotations

import time
import uuid

import structlog
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from gateway.telemetry import metrics
from gateway.telemetry.logging import get_logger

log = get_logger("gateway.access")

_QUIET_PATHS = {"/metrics", "/healthz", "/readyz"}


class RequestContextMiddleware:
    """Assigns a request ID (or keeps the caller's X-Request-ID), binds it to every log line, echoes it
    in the response, rejects oversized bodies, sheds load while the replica is saturated, and writes one
    access log line per request."""

    def __init__(self, app: ASGIApp, max_body_bytes: int) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers") or [])
        incoming = headers.get(b"x-request-id", b"").decode(errors="ignore")[:64]
        request_id = incoming or uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id

        length = headers.get(b"content-length")
        if length and length.isdigit() and int(length) > self.max_body_bytes:
            await _send_error(send, 413, "Request body too large.", request_id)
            return

        if scope.get("method") == "POST" and scope.get("path", "").startswith("/v1/"):
            gw = getattr(scope["app"].state, "gateway", None) if "app" in scope else None
            if gw is not None and gw.overloaded:
                # Answer before reading the body, validating it or touching Redis: a rejection must cost
                # far less than a request, or shedding steals the CPU it is meant to free.
                metrics.LOAD_SHED.inc()
                await _send_error(
                    send,
                    503,
                    "Gateway replica is overloaded; retry shortly.",
                    request_id,
                    error_type="service_unavailable",
                    code="overloaded",
                    headers=[(b"retry-after", b"1")],
                )
                return

        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)
        start = time.perf_counter()
        status = 500

        async def send_wrapper(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message).append("X-Request-ID", request_id)
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            path = scope.get("path", "")
            if path not in _QUIET_PATHS:
                log.info(
                    "request",
                    method=scope.get("method"),
                    path=path,
                    status=status,
                    duration_ms=round((time.perf_counter() - start) * 1000, 2),
                )
            structlog.contextvars.clear_contextvars()


async def _send_error(
    send: Send,
    status: int,
    message: str,
    request_id: str,
    *,
    error_type: str = "invalid_request_error",
    code: str | None = None,
    headers: list[tuple[bytes, bytes]] | None = None,
) -> None:
    import json

    body = json.dumps({"error": {"message": message, "type": error_type, "code": code}}).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"x-request-id", request_id.encode()),
                *(headers or []),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})
