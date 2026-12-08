"""Errors, rendered in the OpenAI error envelope so SDKs surface them properly."""

from __future__ import annotations

from typing import Any


class GatewayError(Exception):
    status_code = 500
    error_type = "server_error"
    code: str | None = None

    def __init__(self, message: str, *, headers: dict[str, str] | None = None, code: str | None = None):
        super().__init__(message)
        self.message = message
        self.headers = headers or {}
        if code:
            self.code = code

    def body(self) -> dict[str, Any]:
        return {"error": {"message": self.message, "type": self.error_type, "code": self.code}}


class BadRequest(GatewayError):
    status_code = 400
    error_type = "invalid_request_error"


class Unauthorized(GatewayError):
    status_code = 401
    error_type = "authentication_error"
    code = "invalid_api_key"


class Forbidden(GatewayError):
    status_code = 403
    error_type = "permission_error"


class NotFound(GatewayError):
    status_code = 404
    error_type = "invalid_request_error"
    code = "model_not_found"


class RateLimited(GatewayError):
    status_code = 429
    error_type = "rate_limit_error"
    code = "rate_limit_exceeded"


class ServiceUnavailable(GatewayError):
    status_code = 503
    error_type = "service_unavailable"


class UpstreamError(GatewayError):
    """A backend failed. `retryable` tells the executor whether another attempt may help."""

    status_code = 502
    error_type = "upstream_error"

    def __init__(self, message: str, *, retryable: bool = True, status: int | None = None, kind: str = "error"):
        super().__init__(message)
        self.retryable = retryable
        self.upstream_status = status
        self.kind = kind  # connect | timeout | ttft_timeout | http_5xx | http_4xx | protocol | saturated


class UpstreamTimeout(UpstreamError):
    status_code = 504
    error_type = "timeout"
