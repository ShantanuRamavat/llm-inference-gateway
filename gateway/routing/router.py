"""Model alias -> ordered list of backend candidates, using the alias's routing strategy."""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from gateway.backends.base import Backend
from gateway.config import BackendConfig, GatewayConfig, ModelAlias, ModelKind, RoutingStrategy
from gateway.errors import BadRequest, NotFound, UpstreamError
from gateway.routing.circuit_breaker import CircuitBreaker
from gateway.telemetry import metrics


@dataclass
class BackendState:
    """Everything the router knows about one backend on this replica."""

    cfg: BackendConfig
    backend: Backend
    breaker: CircuitBreaker
    semaphore: asyncio.Semaphore = field(init=False)
    healthy: bool = True
    consecutive_health_failures: int = 0
    last_health_error: str | None = None
    outstanding: int = 0  # in flight + waiting for a slot; drives least-outstanding routing

    def __post_init__(self) -> None:
        self.semaphore = asyncio.Semaphore(self.cfg.max_concurrency)
        metrics.BACKEND_HEALTHY.labels(backend=self.name).set(1)

    @property
    def name(self) -> str:
        return self.cfg.name

    @property
    def available(self) -> bool:
        return self.healthy and self.breaker.can_attempt()

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:
        """Hold one of the backend's concurrency slots; fail fast if none frees up in time.

        This is the gateway's answer to "one noisy user eats the GPU" at the backend level: past
        max_concurrency, requests queue here (cheap) rather than piling onto the model server.
        """
        self.outstanding += 1
        metrics.BACKEND_INFLIGHT.labels(backend=self.name).set(self.outstanding)
        start = time.perf_counter()
        acquired = False
        try:
            try:
                await asyncio.wait_for(self.semaphore.acquire(), timeout=self.cfg.max_queue_wait_s)
                acquired = True
            except TimeoutError:
                raise UpstreamError(
                    f"backend {self.name} saturated: no slot within {self.cfg.max_queue_wait_s}s",
                    kind="saturated",
                ) from None
            metrics.CONCURRENCY_WAIT.labels(backend=self.name).observe(time.perf_counter() - start)
            yield
        finally:
            if acquired:
                self.semaphore.release()
            self.outstanding -= 1
            metrics.BACKEND_INFLIGHT.labels(backend=self.name).set(self.outstanding)


@dataclass(frozen=True, slots=True)
class Candidate:
    state: BackendState
    upstream_model: str


class _SmoothWeightedRR:
    """Nginx's smooth weighted round-robin: weights 5,1,1 give a,a,b,a,c,a,a rather than a,a,a,a,a,b,c."""

    def __init__(self) -> None:
        self.current: dict[str, int] = {}

    def order(self, items: list[tuple[str, int]]) -> list[str]:
        if not items:
            return []
        total = sum(w for _, w in items)
        for name, w in items:
            self.current[name] = self.current.get(name, 0) + w
        best = max(items, key=lambda it: self.current[it[0]])[0]
        self.current[best] -= total
        rest = sorted((n for n, _ in items if n != best), key=lambda n: -self.current[n])
        return [best, *rest]


class Router:
    def __init__(self, cfg: GatewayConfig, states: dict[str, BackendState], rng: random.Random | None = None):
        self.cfg = cfg
        self.states = states
        self.rng = rng or random.Random()
        self._wrr: dict[str, _SmoothWeightedRR] = {}

    def alias(self, name: str, kind: ModelKind) -> ModelAlias:
        alias = self.cfg.models.get(name)
        if alias is None:
            raise NotFound(f"The model '{name}' does not exist. GET /v1/models lists the available models.")
        if alias.kind is not kind:
            raise BadRequest(f"Model '{name}' is a {alias.kind.value} model, not {kind.value}.")
        return alias

    def candidates(self, alias_name: str, kind: ModelKind) -> list[Candidate]:
        """All targets in try-order. Available backends come first (ordered by strategy), then
        unavailable ones as a last resort, so an all-red board still gets one honest attempt
        rather than an instant 503 if every health check happens to be stale."""
        alias = self.alias(alias_name, kind)
        targets = [(t, self.states[t.backend]) for t in alias.targets if t.backend in self.states]
        up = [(t, s) for t, s in targets if s.available]
        down = [(t, s) for t, s in targets if not s.available]

        if alias.strategy is RoutingStrategy.PRIORITY:
            ordered = up
        elif alias.strategy is RoutingStrategy.WEIGHTED:
            wrr = self._wrr.setdefault(alias_name, _SmoothWeightedRR())
            names = wrr.order([(f"{t.backend}/{t.model}", t.weight) for t, _ in up])
            by_name = {f"{t.backend}/{t.model}": (t, s) for t, s in up}
            ordered = [by_name[n] for n in names]
        else:  # LEAST_OUTSTANDING: fewest in flight first; random tie-break spreads equal backends
            ordered = sorted(up, key=lambda ts: (ts[1].outstanding, self.rng.random()))

        return [Candidate(s, t.model) for t, s in [*ordered, *down]]
