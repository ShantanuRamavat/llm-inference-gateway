"""The gateway service: owns backends, router, batchers, cache, limiter and usage recording, and runs
the per-request pipeline (rate limit -> cache -> route -> batch/forward -> record)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any, TypeVar

import httpx
from redis.asyncio import Redis

from gateway.auth.service import AuthService
from gateway.backends import build_backend
from gateway.backends.base import StreamEvent
from gateway.batching.batcher import MicroBatcher
from gateway.cache import keys as cache_keys
from gateway.cache.service import CachedCompletion, CacheHit, ResponseCache, SemanticCache
from gateway.config import GatewayConfig, ModelKind, Settings
from gateway.errors import RateLimited, ServiceUnavailable, UpstreamError, UpstreamTimeout
from gateway.ratelimit.limiter import Decision, Limits, RateLimiter
from gateway.routing.circuit_breaker import CircuitBreaker
from gateway.routing.retry import backoff_s
from gateway.routing.router import BackendState, Candidate, Router
from gateway.schemas import (
    ChatCompletionRequest,
    Usage,
    chat_chunk,
    chat_completion,
    new_completion_id,
)
from gateway.storage.stores import KeyInfo, KeyStore, UsageRow, UsageStore
from gateway.telemetry import metrics
from gateway.telemetry.logging import get_logger
from gateway.telemetry.runtime import LoopLagMonitor, install_gc_monitor
from gateway.telemetry.tracing import tracer
from gateway.telemetry.usage import UsageRecorder
from gateway.tokens import estimate_messages, estimate_text

log = get_logger(__name__)
T = TypeVar("T")

# Failures that say nothing about the backend's health and must not trip its breaker.
_NON_BREAKER_KINDS = {"saturated", "unsupported", "http_4xx"}


@dataclass
class RequestContext:
    """Per-request bookkeeping; `finish()` turns it into metrics, a usage row and a limiter settlement."""

    request_id: str
    key: KeyInfo
    route: str
    model: str
    limits: Limits
    estimated_prompt_tokens: int = 0
    started: float = field(default_factory=time.perf_counter)
    backend: str | None = None
    cache: str = "miss"
    status: int = 200
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ttft_s: float | None = None
    cost_usd: float = 0.0
    finished: bool = False
    released: bool = False
    embedding: list[float] | None = None  # prompt embedding from the semantic lookup, reused on store

    @property
    def elapsed_s(self) -> float:
        return time.perf_counter() - self.started


def sse(data: dict[str, Any] | str) -> bytes:
    payload = data if isinstance(data, str) else json.dumps(data, separators=(",", ":"))
    return f"data: {payload}\n\n".encode()


class Gateway:
    def __init__(
        self,
        settings: Settings,
        cfg: GatewayConfig,
        redis: Redis,
        key_store: KeyStore,
        usage_store: UsageStore,
        qdrant: Any | None = None,
        http_clients: dict[str, httpx.AsyncClient] | None = None,
    ) -> None:
        self.settings = settings
        self.cfg = cfg
        self.redis = redis
        self.auth = AuthService(key_store, redis, settings.auth_cache_ttl_s)
        self.limiter = RateLimiter(redis)
        self.usage_store = usage_store
        self.usage = UsageRecorder(usage_store, settings.usage_flush_interval_s, settings.usage_batch_size)
        self.states: dict[str, BackendState] = {}
        clients = http_clients or {}
        for b in cfg.backends:
            self.states[b.name] = BackendState(
                cfg=b,
                backend=build_backend(b, clients.get(b.name)),
                breaker=CircuitBreaker(b.name, cfg.defaults.circuit_breaker),
            )
        self.router = Router(cfg, self.states)
        self.batchers: dict[str, MicroBatcher[str, Any]] = {}
        semantic = None
        cache_cfg = cfg.defaults.cache
        if qdrant is not None and cache_cfg.semantic_enabled and cache_cfg.semantic_embedding_model in cfg.models:
            semantic = SemanticCache(qdrant, self._embed_one, cache_cfg)
        self.cache = ResponseCache(redis, cache_cfg, semantic)
        self.qdrant = qdrant
        self._bg: list[asyncio.Task[None]] = []
        self._side_tasks: set[asyncio.Task[None]] = set()
        self.draining = False
        self.loop_monitor = LoopLagMonitor()
        self._stopped = False
        self.inflight = 0
        self._idle = asyncio.Event()
        self._idle.set()

    # ------------------------------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------------------------------

    async def start(self) -> None:
        await self.usage.start()
        if self.settings.bootstrap_api_key:
            await self.auth.ensure_key(self.settings.bootstrap_api_key)
        self._bg.append(asyncio.create_task(self._health_loop(), name="health-checks"))
        self._bg.append(asyncio.create_task(self.loop_monitor.run(), name="event-loop-lag"))
        install_gc_monitor()
        if self.cache.semantic is not None:
            self._bg.append(asyncio.create_task(self._semantic_setup(), name="semantic-cache-setup"))

    async def _semantic_setup(self) -> None:
        """Create the Qdrant collection once the embedding backend answers (it may start after us)."""
        assert self.cache.semantic is not None
        delay = 1.0
        while True:
            try:
                await self.cache.semantic.ensure_collection()
                log.info("semantic_cache_ready", collection=self.cache.semantic.collection)
                break
            except Exception as exc:
                log.warning("semantic_cache_not_ready", error=f"{type(exc).__name__}: {exc}", retry_in_s=delay)
                await asyncio.sleep(delay)
                delay = min(delay * 2, 30)
        while True:  # hourly cleanup of expired points (Qdrant has no TTL)
            await asyncio.sleep(3600)
            with contextlib.suppress(Exception):
                await self.cache.semantic.purge_expired()

    async def stop(self) -> None:
        """Graceful shutdown: refuse new work, let in-flight requests and streams finish, then tear down."""
        if self._stopped:
            return
        self._stopped = True
        self.draining = True
        try:
            await asyncio.wait_for(self._idle.wait(), timeout=self.settings.drain_timeout_s)
        except TimeoutError:
            log.warning("drain_timeout", inflight=self.inflight)
        if self._side_tasks:
            await asyncio.wait(self._side_tasks, timeout=10)
        for task in self._bg:
            task.cancel()
        await asyncio.gather(*self._bg, return_exceptions=True)
        for b in self.batchers.values():
            await b.stop(drain=True)
        await self.usage.stop()
        for s in self.states.values():
            await s.backend.aclose()

    @property
    def overloaded(self) -> bool:
        threshold_ms = self.settings.shed_loop_lag_ms
        return threshold_ms > 0 and self.loop_monitor.lag_s * 1000 > threshold_ms

    def request_started(self) -> None:
        self.inflight += 1
        self._idle.clear()
        metrics.INFLIGHT_REQUESTS.set(self.inflight)

    async def end_request(self, ctx: RequestContext) -> None:
        """Record the request and release its in-flight slot. Safe to call more than once."""
        if ctx.released:
            return
        ctx.released = True
        try:
            await self.finish(ctx)
        finally:
            self.request_finished()

    def request_finished(self) -> None:
        self.inflight -= 1
        metrics.INFLIGHT_REQUESTS.set(self.inflight)
        if self.inflight == 0:
            self._idle.set()

    # ------------------------------------------------------------------------------------------
    # health checks
    # ------------------------------------------------------------------------------------------

    async def _health_loop(self) -> None:
        hc = self.cfg.defaults.health_check
        while True:
            await asyncio.gather(*(self._probe(s) for s in self.states.values()))
            await asyncio.sleep(hc.interval_s)

    async def _probe(self, state: BackendState) -> None:
        hc = self.cfg.defaults.health_check
        try:
            await asyncio.wait_for(state.backend.health(), timeout=hc.timeout_s)
        except Exception as exc:
            state.consecutive_health_failures += 1
            state.last_health_error = f"{type(exc).__name__}: {exc}"[:200]
            if state.healthy and state.consecutive_health_failures >= hc.unhealthy_after:
                state.healthy = False
                log.warning("backend_unhealthy", backend=state.name, error=state.last_health_error)
        else:
            if not state.healthy:
                log.info("backend_recovered", backend=state.name)
            state.healthy = True
            state.consecutive_health_failures = 0
            state.last_health_error = None
        metrics.BACKEND_HEALTHY.labels(backend=state.name).set(int(state.healthy))

    # ------------------------------------------------------------------------------------------
    # auth + rate limiting
    # ------------------------------------------------------------------------------------------

    def limits_for(self, key: KeyInfo) -> Limits:
        d = self.cfg.defaults.rate_limit
        return Limits(
            requests_per_minute=key.requests_per_minute or d.requests_per_minute,
            tokens_per_minute=key.tokens_per_minute or d.tokens_per_minute,
        )

    async def admit(self, ctx: RequestContext) -> Decision:
        with tracer.start_as_current_span("ratelimit"):
            decision = await self.limiter.check(str(ctx.key.id), ctx.limits, ctx.estimated_prompt_tokens)
        if not decision.allowed:
            ctx.status = 429
            raise RateLimited(
                f"Rate limit exceeded ({decision.limited_by} per minute). Retry after {decision.retry_after_s}s.",
                headers={
                    "Retry-After": str(decision.retry_after_s),
                    "X-RateLimit-Remaining-Requests": str(max(0, decision.requests_left)),
                    "X-RateLimit-Remaining-Tokens": str(max(0, decision.tokens_left)),
                },
            )
        return decision

    # ------------------------------------------------------------------------------------------
    # finishing a request
    # ------------------------------------------------------------------------------------------

    async def finish(self, ctx: RequestContext) -> None:
        if ctx.finished:
            return
        ctx.finished = True
        backend = ctx.backend or "none"
        latency = ctx.elapsed_s
        metrics.REQUESTS.labels(ctx.route, ctx.model, backend, str(ctx.status)).inc()
        metrics.REQUEST_LATENCY.labels(ctx.route, ctx.model, backend, ctx.cache).observe(latency)
        if ctx.cache in ("exact", "semantic"):
            metrics.CACHE_HIT_LATENCY.labels(layer=ctx.cache).observe(latency)
        elif ctx.backend:
            metrics.TOKENS.labels(ctx.model, backend, "prompt").inc(ctx.prompt_tokens)
            metrics.TOKENS.labels(ctx.model, backend, "completion").inc(ctx.completion_tokens)
            metrics.COST.labels(ctx.model, backend).inc(ctx.cost_usd)
        # Settle the token bucket: the up-front charge was a prompt estimate; add the difference
        # plus the completion tokens (cache hits used no upstream tokens, so they only paid the estimate).
        if ctx.status < 400 and ctx.cache not in ("exact", "semantic"):
            owed = ctx.prompt_tokens - ctx.estimated_prompt_tokens + ctx.completion_tokens
            if owed > 0:
                try:
                    await self.limiter.charge(str(ctx.key.id), ctx.limits, owed)
                except Exception as exc:
                    log.warning("ratelimit_charge_failed", error=str(exc))
        self.usage.record(
            UsageRow(
                key_id=ctx.key.id,
                request_id=ctx.request_id,
                route=ctx.route,
                model=ctx.model,
                backend=ctx.backend,
                status=ctx.status,
                prompt_tokens=ctx.prompt_tokens,
                completion_tokens=ctx.completion_tokens,
                latency_ms=round(latency * 1000, 3),
                ttft_ms=round(ctx.ttft_s * 1000, 3) if ctx.ttft_s is not None else None,
                cost_usd=ctx.cost_usd,
                cache=ctx.cache,
            )
        )

    # ------------------------------------------------------------------------------------------
    # executor: retries, failover, breakers, concurrency slots
    # ------------------------------------------------------------------------------------------

    async def execute(
        self,
        alias: str,
        kind: ModelKind,
        op: Callable[[Candidate], Awaitable[T]],
        *,
        hold: AsyncExitStack | None = None,
        use_slot: bool = True,
        manage_breaker: bool = True,
    ) -> tuple[T, Candidate]:
        """Run `op` against the alias's candidates until one succeeds.

        Order: walk the candidates (failover to a different backend is immediate); once all have been
        tried, wrap around and retry with exponential backoff + jitter, up to max_attempts in total.
        With `hold`, the winning attempt's concurrency slot is handed to the caller's exit stack and
        stays held until the caller closes it (used by streams, which outlive this call).
        """
        retry_cfg = self.cfg.defaults.retry
        candidates = self.router.candidates(alias, kind)
        attempts = 0
        tried: set[str] = set()
        last_error: UpstreamError | None = None
        idx = 0
        skipped_in_a_row = 0
        while attempts < retry_cfg.max_attempts and candidates:
            cand = candidates[idx % len(candidates)]
            idx += 1
            state = cand.state
            breaker_ok = state.breaker.acquire() if manage_breaker else state.breaker.can_attempt()
            if not breaker_ok:
                skipped_in_a_row += 1
                if skipped_in_a_row >= len(candidates):
                    break  # every breaker is open
                continue
            skipped_in_a_row = 0
            if state.name in tried:
                # Retrying a backend we already tried: back off so a struggling server can recover.
                await asyncio.sleep(backoff_s(attempts, retry_cfg.base_backoff_ms, retry_cfg.max_backoff_ms))
            if attempts > 0:
                metrics.RETRIES.labels(model=alias).inc()
            attempts += 1
            tried.add(state.name)
            stack = AsyncExitStack()
            try:
                with tracer.start_as_current_span("backend", attributes={"backend": state.name, "attempt": attempts}):
                    if use_slot:
                        with tracer.start_as_current_span("queue.concurrency"):
                            await stack.enter_async_context(state.slot())
                    result = await op(cand)
            except UpstreamError as exc:
                await stack.aclose()
                metrics.UPSTREAM_ERRORS.labels(backend=state.name, kind=exc.kind).inc()
                if manage_breaker:
                    if exc.kind in _NON_BREAKER_KINDS:
                        state.breaker.release_probe()
                    else:
                        state.breaker.record_failure()
                log.warning(
                    "upstream_attempt_failed",
                    backend=state.name,
                    kind=exc.kind,
                    error=exc.message,
                    attempt=attempts,
                    retryable=exc.retryable,
                )
                if not exc.retryable:
                    raise
                last_error = exc
                continue
            except BaseException:
                await stack.aclose()
                if manage_breaker:
                    state.breaker.release_probe()
                raise
            if manage_breaker:
                state.breaker.record_success()
            if state is not candidates[0].state:
                metrics.FAILOVERS.labels(model=alias).inc()
            if hold is not None:
                hold.push_async_exit(stack)
            else:
                await stack.aclose()
            return result, cand
        if last_error is not None:
            raise last_error
        raise ServiceUnavailable(f"No healthy backend available for model '{alias}'.", headers={"Retry-After": "5"})

    # ------------------------------------------------------------------------------------------
    # chat
    # ------------------------------------------------------------------------------------------

    def _cost(self, backend: str, prompt: int, completion: int) -> float:
        return self.states[backend].cfg.pricing.cost(prompt, completion)

    async def cache_lookup(
        self, req: ChatCompletionRequest, ctx: RequestContext, cache_control: str | None
    ) -> CacheHit | None:
        if not cache_keys.is_cacheable(req, cache_control):
            ctx.cache = "bypass"
            return None
        with tracer.start_as_current_span("cache"):
            try:
                found = await self.cache.lookup(req)
            except Exception as exc:
                log.warning("cache_lookup_failed", error=str(exc))
                return None
        ctx.embedding = found.vector
        hit = found.hit
        if hit is not None:
            ctx.cache = hit.layer
            ctx.backend = hit.entry.backend
            ctx.prompt_tokens = hit.entry.prompt_tokens
            ctx.completion_tokens = hit.entry.completion_tokens
            metrics.CACHE_SAVED_USD.labels(layer=hit.layer).inc(hit.entry.cost_usd)
        return hit

    async def _cache_store(
        self, req: ChatCompletionRequest, ctx: RequestContext, content: str, finish_reason: str
    ) -> None:
        if ctx.cache != "miss" or finish_reason not in ("stop", "length"):
            return
        entry = CachedCompletion(
            content=content,
            finish_reason=finish_reason,
            prompt_tokens=ctx.prompt_tokens,
            completion_tokens=ctx.completion_tokens,
            backend=ctx.backend,
            cost_usd=ctx.cost_usd,
        )
        try:
            await self.cache.store_exact(req, entry)  # one Redis SET: cheap enough to do inline
        except Exception as exc:
            log.warning("cache_store_failed", error=str(exc))
        if self.cache.semantic is not None:
            # Embedding + vector upsert stay off the response path; the lookup's embedding is reused.
            self._spawn(self.cache.store_semantic(req, entry, ctx.embedding))

    def _spawn(self, coro: Coroutine[Any, Any, None]) -> None:
        """Fire-and-forget work that must still finish before shutdown (tracked, drained in stop())."""
        task = asyncio.create_task(coro)
        self._side_tasks.add(task)
        task.add_done_callback(self._side_tasks.discard)

    async def chat(self, req: ChatCompletionRequest, ctx: RequestContext) -> dict[str, Any]:
        """Non-streaming chat completion."""

        async def op(cand: Candidate) -> Any:
            timeouts = cand.state.cfg.timeouts
            try:
                async with asyncio.timeout(timeouts.total_s):
                    return await cand.state.backend.chat(req, cand.upstream_model)
            except TimeoutError:
                raise UpstreamTimeout(
                    f"{cand.state.name}: no response within {timeouts.total_s}s", kind="timeout"
                ) from None

        result, cand = await self.execute(req.model, ModelKind.CHAT, op)
        ctx.backend = cand.state.name
        ctx.prompt_tokens = result.prompt_tokens or ctx.estimated_prompt_tokens
        ctx.completion_tokens = result.completion_tokens or estimate_text(result.content)
        ctx.cost_usd = self._cost(cand.state.name, ctx.prompt_tokens, ctx.completion_tokens)
        await self._cache_store(req, ctx, result.content, result.finish_reason)
        usage = Usage(
            prompt_tokens=ctx.prompt_tokens,
            completion_tokens=ctx.completion_tokens,
            total_tokens=ctx.prompt_tokens + ctx.completion_tokens,
        )
        if result.raw is not None:
            body: dict[str, Any] = dict(result.raw)
            body["model"] = req.model
            body["usage"] = {**(body.get("usage") or {}), **usage.model_dump()}
            return body
        return chat_completion(model=req.model, content=result.content, usage=usage, finish_reason=result.finish_reason)

    def cached_chat_response(self, req: ChatCompletionRequest, hit: CacheHit) -> dict[str, Any]:
        e = hit.entry
        return chat_completion(
            model=req.model,
            content=e.content,
            finish_reason=e.finish_reason,
            usage=Usage(
                prompt_tokens=e.prompt_tokens,
                completion_tokens=e.completion_tokens,
                total_tokens=e.prompt_tokens + e.completion_tokens,
            ),
        )

    async def cached_chat_stream(
        self, req: ChatCompletionRequest, hit: CacheHit, ctx: RequestContext
    ) -> AsyncIterator[bytes]:
        """Replay a cached answer as an SSE stream, a few words per chunk."""
        try:
            cid = new_completion_id()
            yield sse(chat_chunk(completion_id=cid, model=req.model, role="assistant", content=""))
            words = hit.entry.content.split(" ")
            for i in range(0, len(words), 8):
                piece = " ".join(words[i : i + 8]) + (" " if i + 8 < len(words) else "")
                yield sse(chat_chunk(completion_id=cid, model=req.model, content=piece))
            yield sse(chat_chunk(completion_id=cid, model=req.model, finish_reason=hit.entry.finish_reason))
            if (req.stream_options or {}).get("include_usage"):
                yield sse(
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "model": req.model,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": ctx.prompt_tokens,
                            "completion_tokens": ctx.completion_tokens,
                            "total_tokens": ctx.prompt_tokens + ctx.completion_tokens,
                        },
                    }
                )
            yield sse("[DONE]")
        except (asyncio.CancelledError, GeneratorExit):
            ctx.status = 499
            raise
        finally:
            await self.end_request(ctx)

    async def open_stream(
        self, req: ChatCompletionRequest, ctx: RequestContext
    ) -> tuple[AsyncIterator[bytes], Callable[[], Awaitable[None]]]:
        """Pick a backend and wait for its first token, retrying/failing over as needed. Only after
        the first token arrives is the client sent HTTP 200: until then a retry is invisible to it,
        and after it a retry would duplicate text, so failures mid-stream are reported, not retried."""
        hold = AsyncExitStack()

        async def op(cand: Candidate) -> tuple[StreamEvent, AsyncIterator[StreamEvent]]:
            agen = cand.state.backend.stream_chat(req, cand.upstream_model)
            ttft = cand.state.cfg.timeouts.ttft_s
            try:
                async with asyncio.timeout(ttft):
                    first = await anext(agen)
                    # Skip role-only / empty chunks so TTFT measures the first real token.
                    while not first.text and first.finish_reason is None and first.usage is None:
                        first = await anext(agen)
            except TimeoutError:
                await _aclose(agen)
                raise UpstreamTimeout(
                    f"{cand.state.name}: no first token within {ttft}s", kind="ttft_timeout"
                ) from None
            except StopAsyncIteration:
                raise UpstreamError(f"{cand.state.name}: stream ended before any token", kind="protocol") from None
            except BaseException:
                await _aclose(agen)
                raise
            return first, agen

        try:
            (first, agen), cand = await self.execute(req.model, ModelKind.CHAT, op, hold=hold)
        except BaseException:
            await hold.aclose()
            raise
        ctx.backend = cand.state.name
        ctx.ttft_s = ctx.elapsed_s
        metrics.TTFT.labels(req.model, cand.state.name).observe(ctx.ttft_s)

        async def abandon() -> None:
            # Called by the response if the relay generator never got to run its own cleanup
            # (e.g. the client vanished before the first byte was sent).
            if not ctx.released:
                ctx.status = 499
            await self._release_stream(agen, hold, ctx)

        return self._relay(req, ctx, cand, first, agen, hold), abandon

    async def _release_stream(
        self, agen: AsyncIterator[StreamEvent], hold: AsyncExitStack, ctx: RequestContext
    ) -> None:
        """Idempotent: close the upstream stream, free the concurrency slot, record the request."""
        try:
            await _aclose(agen)
        finally:
            try:
                await hold.aclose()
            finally:
                await self.end_request(ctx)

    async def _relay(
        self,
        req: ChatCompletionRequest,
        ctx: RequestContext,
        cand: Candidate,
        first: StreamEvent,
        agen: AsyncIterator[StreamEvent],
        hold: AsyncExitStack,
    ) -> AsyncIterator[bytes]:
        state = cand.state
        want_usage = bool((req.stream_options or {}).get("include_usage"))
        deadline = time.monotonic() + state.cfg.timeouts.total_s
        parts: list[str] = []
        finish_reason: str | None = None
        upstream_usage: dict[str, Any] | None = None
        completed = False
        first_token_at = time.perf_counter()
        sent_role = False

        def render(ev: StreamEvent) -> bytes | None:
            nonlocal sent_role
            chunk = ev.chunk
            if chunk is None:
                return None
            if not chunk.get("choices"):
                # Usage-only final chunk: forward only if the client asked for it (some client code
                # indexes choices[0] unconditionally).
                return sse({**chunk, "model": req.model}) if want_usage else None
            chunk = {**chunk, "model": req.model}
            if not sent_role:
                choice = dict(chunk["choices"][0])
                choice["delta"] = {"role": "assistant", **(choice.get("delta") or {})}
                chunk["choices"] = [choice, *chunk["choices"][1:]]
                sent_role = True
            return sse(chunk)

        def absorb(ev: StreamEvent) -> None:
            nonlocal finish_reason, upstream_usage
            if ev.text:
                parts.append(ev.text)
            if ev.finish_reason:
                finish_reason = ev.finish_reason
            if ev.usage:
                upstream_usage = ev.usage

        try:
            absorb(first)
            out = render(first)
            if out:
                yield out
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise UpstreamTimeout(
                        f"{state.name}: stream exceeded {state.cfg.timeouts.total_s}s", kind="timeout"
                    )
                try:
                    async with asyncio.timeout(remaining):
                        ev = await anext(agen)
                except StopAsyncIteration:
                    break
                except TimeoutError:
                    raise UpstreamTimeout(f"{state.name}: stream exceeded total timeout", kind="timeout") from None
                absorb(ev)
                out = render(ev)
                if out:
                    yield out  # yield suspends until the ASGI server has handed the bytes on: backpressure
            completed = True
            yield sse("[DONE]")
        except Exception as exc:
            # Mid-stream failure. Retrying now would make the client see duplicated text, so report it.
            err = (
                exc
                if isinstance(exc, UpstreamError)
                else UpstreamError(f"{state.name}: {type(exc).__name__}: {exc}", kind="protocol")
            )
            ctx.status = 502
            state.breaker.record_failure()
            metrics.UPSTREAM_ERRORS.labels(backend=state.name, kind=err.kind).inc()
            log.warning("stream_failed_midway", backend=state.name, error=err.message)
            yield sse({"error": {"message": err.message, "type": err.error_type, "code": err.kind}})
        except (asyncio.CancelledError, GeneratorExit):
            ctx.status = 499  # client closed the connection; nginx's convention
            raise
        finally:
            text = "".join(parts)
            u = upstream_usage or {}
            ctx.prompt_tokens = int(u.get("prompt_tokens") or ctx.estimated_prompt_tokens)
            ctx.completion_tokens = int(u.get("completion_tokens") or estimate_text(text))
            ctx.cost_usd = self._cost(state.name, ctx.prompt_tokens, ctx.completion_tokens)
            decode_s = time.perf_counter() - first_token_at
            if ctx.completion_tokens > 1 and decode_s > 0:
                metrics.TOKENS_PER_SECOND.labels(req.model, state.name).observe((ctx.completion_tokens - 1) / decode_s)
            try:
                if completed and finish_reason:
                    await self._cache_store(req, ctx, text, finish_reason)
            finally:
                # Closing the upstream generator closes the HTTP stream to the backend, so it stops
                # generating tokens nobody will read.
                await self._release_stream(agen, hold, ctx)

    # ------------------------------------------------------------------------------------------
    # embeddings and classification (micro-batched where configured)
    # ------------------------------------------------------------------------------------------

    def _batcher(self, cand: Candidate, kind: ModelKind) -> MicroBatcher[str, Any] | None:
        bcfg = cand.state.cfg.batching
        if not bcfg.enabled:
            return None
        name = f"{cand.state.name}:{kind.value}:{cand.upstream_model}"
        batcher = self.batchers.get(name)
        if batcher is None:
            state, model = cand.state, cand.upstream_model

            async def run_batch(items: list[str]) -> list[Any]:
                # One slot and one breaker verdict per *batch*, not per caller.
                try:
                    async with state.slot():
                        with tracer.start_as_current_span("backend.batch", attributes={"batch.size": len(items)}):
                            if kind is ModelKind.CLASSIFY:
                                out: list[Any] = await state.backend.classify(items, model)
                            else:
                                out = await state.backend.embed(items, model)
                except UpstreamError as exc:
                    if exc.kind not in _NON_BREAKER_KINDS:
                        state.breaker.record_failure()
                    raise
                state.breaker.record_success()
                return out

            batcher = MicroBatcher(
                name,
                run_batch,
                max_batch_size=bcfg.max_batch_size,
                max_wait_ms=bcfg.max_wait_ms,
                max_queue=bcfg.max_queue,
                max_concurrent_batches=bcfg.max_concurrent_batches,
            )
            batcher.start()
            self.batchers[name] = batcher
        return batcher

    async def _run_list(self, alias: str, kind: ModelKind, inputs: list[str]) -> tuple[list[Any], str]:
        async def batched(cand: Candidate) -> list[Any]:
            batcher = self._batcher(cand, kind)
            assert batcher is not None
            with tracer.start_as_current_span("queue.batch"):
                return await batcher.submit_many(inputs)

        async def direct(cand: Candidate) -> list[Any]:
            if kind is ModelKind.CLASSIFY:
                return await cand.state.backend.classify(inputs, cand.upstream_model)
            return await cand.state.backend.embed(inputs, cand.upstream_model)

        # The batched path takes its slot and records its breaker verdict once per *batch*, inside
        # the batcher; the direct path does the same per call here.
        async def op(cand: Candidate) -> list[Any]:
            if cand.state.cfg.batching.enabled:
                return await batched(cand)
            state = cand.state
            try:
                async with state.slot():
                    out = await direct(cand)
            except UpstreamError as exc:
                if exc.kind not in _NON_BREAKER_KINDS:
                    state.breaker.record_failure()
                raise
            state.breaker.record_success()
            return out

        result, cand = await self.execute(alias, kind, op, use_slot=False, manage_breaker=False)
        return result, cand.state.name

    async def embeddings(self, alias: str, inputs: list[str], ctx: RequestContext) -> list[list[float]]:
        vectors, backend = await self._run_list(alias, ModelKind.EMBEDDINGS, inputs)
        ctx.backend = backend
        ctx.prompt_tokens = sum(estimate_text(t) for t in inputs)
        ctx.cost_usd = self._cost(backend, ctx.prompt_tokens, 0)
        return vectors

    async def classify(self, alias: str, inputs: list[str], ctx: RequestContext) -> list[dict[str, Any]]:
        results, backend = await self._run_list(alias, ModelKind.CLASSIFY, inputs)
        ctx.backend = backend
        ctx.prompt_tokens = sum(estimate_text(t) for t in inputs)
        ctx.cost_usd = self._cost(backend, ctx.prompt_tokens, 0)
        return results

    async def _embed_one(self, text: str) -> list[float]:
        """Embedder used by the semantic cache: goes through the same routing and batching."""
        alias = self.cfg.defaults.cache.semantic_embedding_model
        assert alias is not None
        vectors, _ = await self._run_list(alias, ModelKind.EMBEDDINGS, [text])
        return list(vectors[0])

    # ------------------------------------------------------------------------------------------
    # admin views
    # ------------------------------------------------------------------------------------------

    def backends_view(self) -> list[dict[str, Any]]:
        out = []
        for s in self.states.values():
            out.append(
                {
                    "name": s.name,
                    "type": s.cfg.type.value,
                    "base_url": s.cfg.base_url,
                    "healthy": s.healthy,
                    "last_health_error": s.last_health_error,
                    "circuit_breaker": s.breaker.snapshot(),
                    "outstanding": s.outstanding,
                    "max_concurrency": s.cfg.max_concurrency,
                    "batching": s.cfg.batching.enabled,
                }
            )
        return out

    def estimate_prompt(self, req: ChatCompletionRequest) -> int:
        return estimate_messages(req.messages)


async def _aclose(agen: AsyncIterator[Any]) -> None:
    close = getattr(agen, "aclose", None)
    if close is not None:
        with contextlib.suppress(Exception):
            await close()
