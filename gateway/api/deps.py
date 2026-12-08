from __future__ import annotations

import hmac

from fastapi import Header, Request

from gateway.auth.service import parse_bearer
from gateway.core import Gateway
from gateway.errors import Forbidden, ServiceUnavailable, Unauthorized
from gateway.storage.stores import KeyInfo
from gateway.telemetry.tracing import tracer


def get_gateway(request: Request) -> Gateway:
    gw: Gateway = request.app.state.gateway
    return gw


async def require_key(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
) -> KeyInfo:
    gw = get_gateway(request)
    if gw.draining:
        raise ServiceUnavailable(
            "Gateway is shutting down; retry on another replica.", headers={"Retry-After": "1", "Connection": "close"}
        )
    with tracer.start_as_current_span("auth"):
        return await gw.auth.authenticate(parse_bearer(authorization, x_api_key))


async def require_admin(
    request: Request,
    authorization: str | None = Header(default=None),
    x_admin_token: str | None = Header(default=None),
) -> None:
    gw = get_gateway(request)
    token = x_admin_token
    if token is None and authorization:
        scheme, _, value = authorization.partition(" ")
        token = value.strip() if scheme.lower() == "bearer" else None
    if not token:
        raise Unauthorized("Admin token required.")
    if not hmac.compare_digest(token.encode(), gw.settings.admin_token.encode()):
        raise Forbidden("Invalid admin token.")


def request_id(request: Request) -> str:
    rid: str = request.scope.get("state", {}).get("request_id", "")
    return rid
