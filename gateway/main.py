"""App factory and process lifecycle."""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError

from gateway.api import routes_admin, routes_v1
from gateway.api.middleware import RequestContextMiddleware
from gateway.config import GatewayConfig, Settings, load_config
from gateway.core import Gateway
from gateway.errors import GatewayError
from gateway.storage.stores import (
    Database,
    KeyStore,
    MemoryKeyStore,
    MemoryUsageStore,
    SqlKeyStore,
    SqlUsageStore,
    UsageStore,
)
from gateway.telemetry.logging import configure_logging, get_logger
from gateway.telemetry.runtime import freeze_startup_heap
from gateway.telemetry.tracing import setup_tracing, shutdown_tracing

log = get_logger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    config: GatewayConfig | None = None,
    redis: Redis | None = None,
    key_store: KeyStore | None = None,
    usage_store: UsageStore | None = None,
    qdrant: Any | None = None,
    http_clients: dict[str, httpx.AsyncClient] | None = None,
) -> FastAPI:
    """Build the app. Production passes nothing; tests inject fakes for any dependency."""
    settings = settings or Settings()
    configure_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg = config or load_config(settings.config_path)
        r = redis or Redis.from_url(settings.redis_url, health_check_interval=30)
        db: Database | None = None
        ks, us = key_store, usage_store
        if ks is None or us is None:
            if settings.use_postgres:
                db = Database(settings.database_url)
                await db.create_schema()
                ks, us = ks or SqlKeyStore(db), us or SqlUsageStore(db)
            else:
                ks, us = ks or MemoryKeyStore(), us or MemoryUsageStore()
        q = qdrant
        if q is None and settings.qdrant_url:
            from qdrant_client import AsyncQdrantClient

            q = AsyncQdrantClient(url=settings.qdrant_url, timeout=5)

        gw = Gateway(settings, cfg, r, ks, us, qdrant=q, http_clients=http_clients)
        app.state.gateway = gw
        await gw.start()
        freeze_startup_heap()
        log.info("gateway_started", backends=[b.name for b in cfg.backends], models=list(cfg.models))
        try:
            yield
        finally:
            log.info("gateway_draining", inflight=gw.inflight)
            await gw.stop()
            if redis is None:
                await r.aclose()
            if db is not None:
                await db.close()
            if qdrant is None and q is not None:
                with contextlib.suppress(Exception):
                    await q.close()
            shutdown_tracing()
            log.info("gateway_stopped")

    app = FastAPI(title="LLM Inference Gateway", version="0.1.0", lifespan=lifespan)
    app.add_middleware(RequestContextMiddleware, max_body_bytes=settings.max_request_body_bytes)
    app.include_router(routes_v1.router)
    app.include_router(routes_admin.router)
    setup_tracing(app, settings.service_name, settings.otlp_endpoint)

    @app.exception_handler(GatewayError)
    async def _gateway_error(_: Request, exc: GatewayError) -> JSONResponse:
        return JSONResponse(exc.body(), status_code=routes_v1.error_status(exc), headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(p) for p in first.get("loc", []) if p != "body")
        message = f"{loc}: {first.get('msg', 'invalid request')}" if loc else first.get("msg", "invalid request")
        return JSONResponse(
            {"error": {"message": message, "type": "invalid_request_error", "param": loc or None, "code": None}},
            status_code=400,
        )

    @app.exception_handler(RedisConnectionError)
    @app.exception_handler(RedisTimeoutError)
    async def _redis_down(_: Request, exc: Exception) -> JSONResponse:
        # Auth and rate limiting can't be enforced without Redis: fail closed, and tell clients to retry.
        log.error("redis_unavailable", error=str(exc))
        return JSONResponse(
            {"error": {"message": "Gateway state store unavailable.", "type": "service_unavailable", "code": None}},
            status_code=503,
            headers={"Retry-After": "2"},
        )

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled_error", error=str(exc))
        return JSONResponse(
            {"error": {"message": "Internal gateway error.", "type": "server_error", "code": None}}, status_code=500
        )

    @app.get("/healthz", include_in_schema=False)
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz", include_in_schema=False)
    async def readyz(request: Request) -> Response:
        gw: Gateway | None = getattr(request.app.state, "gateway", None)
        if gw is None or gw.draining:
            return JSONResponse({"status": "draining"}, status_code=503)
        try:
            await gw.redis.ping()
        except Exception:
            return JSONResponse({"status": "redis unavailable"}, status_code=503)
        return JSONResponse({"status": "ready"})

    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


def app() -> FastAPI:
    """Uvicorn factory: `uvicorn gateway.main:app --factory`."""
    return create_app()
