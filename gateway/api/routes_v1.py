"""OpenAI-compatible endpoints. Each runs: auth -> rate limit -> cache -> route -> forward/batch -> record."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, Response

from gateway.api.deps import get_gateway, request_id, require_key
from gateway.api.streaming import DisconnectAwareStreamingResponse
from gateway.config import ModelKind
from gateway.core import Gateway, RequestContext
from gateway.errors import GatewayError, UpstreamError
from gateway.ratelimit.limiter import Decision
from gateway.schemas import (
    ChatCompletionRequest,
    Classification,
    ClassifyRequest,
    ClassifyResponse,
    EmbeddingsRequest,
    Usage,
)
from gateway.storage.stores import KeyInfo
from gateway.tokens import estimate_text

router = APIRouter(prefix="/v1")


def error_status(exc: Exception) -> int:
    if isinstance(exc, UpstreamError) and not exc.retryable and exc.upstream_status:
        return exc.upstream_status  # e.g. the backend rejected the request as invalid: pass its 4xx through
    if isinstance(exc, GatewayError):
        return exc.status_code
    return 500


def _headers(ctx: RequestContext, decision: Decision | None) -> dict[str, str]:
    h = {"X-Gateway-Cache": ctx.cache}
    if ctx.backend:
        h["X-Gateway-Backend"] = ctx.backend
    if decision is not None:
        h["X-RateLimit-Limit-Requests"] = str(ctx.limits.requests_per_minute)
        h["X-RateLimit-Remaining-Requests"] = str(max(0, decision.requests_left))
        h["X-RateLimit-Limit-Tokens"] = str(ctx.limits.tokens_per_minute)
        h["X-RateLimit-Remaining-Tokens"] = str(max(0, decision.tokens_left))
    return h


def _context(
    gw: Gateway, request: Request, key: KeyInfo, route: str, model: str, estimated_tokens: int
) -> RequestContext:
    return RequestContext(
        request_id=request_id(request),
        key=key,
        route=route,
        model=model,
        limits=gw.limits_for(key),
        estimated_prompt_tokens=estimated_tokens,
    )


@router.get("/models")
async def list_models(gw: Gateway = Depends(get_gateway), _: KeyInfo = Depends(require_key)) -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {
                "id": name,
                "object": "model",
                "created": 0,
                "owned_by": "llm-gateway",
                "kind": m.kind.value,
                "backends": [t.backend for t in m.targets],
            }
            for name, m in gw.cfg.models.items()
        ],
    }


@router.post("/chat/completions")
async def chat_completions(
    body: ChatCompletionRequest,
    request: Request,
    gw: Gateway = Depends(get_gateway),
    key: KeyInfo = Depends(require_key),
) -> Response:
    ctx = _context(gw, request, key, "chat", body.model, gw.estimate_prompt(body))
    gw.request_started()
    handed_off = False  # once a stream response owns the context, it ends the request itself
    try:
        gw.router.alias(body.model, ModelKind.CHAT)  # unknown model -> 404 before any budget is spent
        decision = await gw.admit(ctx)
        hit = await gw.cache_lookup(body, ctx, request.headers.get("cache-control"))
        if hit is not None:
            if body.stream:
                handed_off = True
                return _stream_response(
                    gw.cached_chat_stream(body, hit, ctx), ctx, decision, lambda: gw.end_request(ctx)
                )
            return JSONResponse(gw.cached_chat_response(body, hit), headers=_headers(ctx, decision))
        if body.stream:
            stream, abandon = await gw.open_stream(body, ctx)
            handed_off = True
            return _stream_response(stream, ctx, decision, abandon)
        result = await gw.chat(body, ctx)
        return JSONResponse(result, headers=_headers(ctx, decision))
    except BaseException as exc:
        ctx.status = error_status(exc) if isinstance(exc, Exception) else 499
        raise
    finally:
        if not handed_off:
            await gw.end_request(ctx)


def _stream_response(
    stream: AsyncIterator[bytes], ctx: RequestContext, decision: Decision, abandon: Callable[[], Awaitable[None]]
) -> Response:
    headers = _headers(ctx, decision)
    headers["Cache-Control"] = "no-cache"
    headers["X-Accel-Buffering"] = "no"  # tell nginx-style proxies not to buffer the stream
    return DisconnectAwareStreamingResponse(stream, headers=headers, on_abandon=abandon)


@router.post("/embeddings")
async def embeddings(
    body: EmbeddingsRequest,
    request: Request,
    gw: Gateway = Depends(get_gateway),
    key: KeyInfo = Depends(require_key),
) -> Response:
    inputs = body.inputs
    ctx = _context(gw, request, key, "embeddings", body.model, sum(estimate_text(t) for t in inputs))
    gw.request_started()
    try:
        gw.router.alias(body.model, ModelKind.EMBEDDINGS)
        decision = await gw.admit(ctx)
        vectors = await gw.embeddings(body.model, inputs, ctx)
        usage = {"prompt_tokens": ctx.prompt_tokens, "total_tokens": ctx.prompt_tokens}
        return JSONResponse(
            {
                "object": "list",
                "data": [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vectors)],
                "model": body.model,
                "usage": usage,
            },
            headers=_headers(ctx, decision),
        )
    except BaseException as exc:
        ctx.status = error_status(exc) if isinstance(exc, Exception) else 499
        raise
    finally:
        await gw.end_request(ctx)


@router.post("/classify")
async def classify(
    body: ClassifyRequest,
    request: Request,
    gw: Gateway = Depends(get_gateway),
    key: KeyInfo = Depends(require_key),
) -> Response:
    inputs = body.inputs
    ctx = _context(gw, request, key, "classify", body.model, sum(estimate_text(t) for t in inputs))
    gw.request_started()
    try:
        gw.router.alias(body.model, ModelKind.CLASSIFY)
        decision = await gw.admit(ctx)
        results = await gw.classify(body.model, inputs, ctx)
        resp = ClassifyResponse(
            model=body.model,
            data=[
                Classification(index=i, label=r["label"], score=r["score"], scores=r.get("scores"))
                for i, r in enumerate(results)
            ],
            usage=Usage(prompt_tokens=ctx.prompt_tokens, total_tokens=ctx.prompt_tokens),
        )
        return JSONResponse(resp.model_dump(), headers=_headers(ctx, decision))
    except BaseException as exc:
        ctx.status = error_status(exc) if isinstance(exc, Exception) else 499
        raise
    finally:
        await gw.end_request(ctx)
