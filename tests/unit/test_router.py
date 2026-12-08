from __future__ import annotations

import random
from collections import Counter

import pytest

from gateway.backends import build_backend
from gateway.config import BackendConfig, BreakerConfig, GatewayConfig, ModelKind
from gateway.errors import BadRequest, NotFound
from gateway.routing.circuit_breaker import CircuitBreaker
from gateway.routing.retry import backoff_s
from gateway.routing.router import BackendState, Router


def build(strategy: str, targets: list[dict]) -> Router:
    names = sorted({t["backend"] for t in targets})
    cfg = GatewayConfig.model_validate(
        {
            "backends": [{"name": n, "type": "openai", "base_url": f"http://{n}"} for n in names],
            "models": {"m": {"kind": "chat", "strategy": strategy, "targets": targets}},
        }
    )
    states = {}
    for n in names:
        bc = BackendConfig(name=n, type="openai", base_url=f"http://{n}")
        states[n] = BackendState(
            cfg=bc, backend=build_backend(bc), breaker=CircuitBreaker(n, BreakerConfig(failure_threshold=1))
        )
    return Router(cfg, states, rng=random.Random(0))


def names(router: Router) -> list[str]:
    return [c.state.name for c in router.candidates("m", ModelKind.CHAT)]


def test_priority_keeps_config_order():
    r = build("priority", [{"backend": "a", "model": "x"}, {"backend": "b", "model": "y"}])
    assert names(r) == ["a", "b"]
    assert [c.upstream_model for c in r.candidates("m", ModelKind.CHAT)] == ["x", "y"]


def test_open_breaker_moves_backend_to_the_back():
    r = build("priority", [{"backend": "a", "model": "x"}, {"backend": "b", "model": "x"}])
    r.states["a"].breaker.record_failure()  # threshold 1 -> open
    assert names(r) == ["b", "a"]


def test_unhealthy_backend_moves_to_the_back():
    r = build("priority", [{"backend": "a", "model": "x"}, {"backend": "b", "model": "x"}])
    r.states["a"].healthy = False
    assert names(r) == ["b", "a"]


def test_weighted_round_robin_matches_weights_and_interleaves():
    r = build("weighted", [{"backend": "a", "model": "x", "weight": 3}, {"backend": "b", "model": "x", "weight": 1}])
    firsts = [names(r)[0] for _ in range(8)]
    assert Counter(firsts) == {"a": 6, "b": 2}
    assert firsts[:4].count("b") == 1  # smooth: b shows up within each cycle of 4


def test_least_outstanding_prefers_idle_backend():
    r = build("least_outstanding", [{"backend": "a", "model": "x"}, {"backend": "b", "model": "x"}])
    r.states["a"].outstanding = 5
    assert names(r) == ["b", "a"]
    r.states["b"].outstanding = 9
    assert names(r) == ["a", "b"]


def test_unknown_model_and_wrong_kind():
    r = build("priority", [{"backend": "a", "model": "x"}])
    with pytest.raises(NotFound):
        r.candidates("nope", ModelKind.CHAT)
    with pytest.raises(BadRequest):
        r.candidates("m", ModelKind.EMBEDDINGS)


def test_backoff_is_bounded_and_grows():
    rng = random.Random(1)
    assert backoff_s(0, 50, 1000) == 0
    for attempt in range(1, 10):
        cap = min(1000, 50 * 2 ** (attempt - 1)) / 1000
        samples = [backoff_s(attempt, 50, 1000, rng) for _ in range(200)]
        assert all(0 <= s <= cap for s in samples)
        assert max(samples) > cap * 0.8  # full jitter really uses the whole range
