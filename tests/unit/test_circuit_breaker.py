from __future__ import annotations

from gateway.config import BreakerConfig
from gateway.routing.circuit_breaker import BreakerState, CircuitBreaker


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def make(threshold: int = 3, window: float = 10, cooldown: float = 5):
    clock = Clock()
    cb = CircuitBreaker("b", BreakerConfig(failure_threshold=threshold, window_s=window, cooldown_s=cooldown), clock)
    return cb, clock


def test_opens_after_threshold_failures_in_window():
    cb, _ = make()
    for _ in range(2):
        cb.record_failure()
    assert cb.state is BreakerState.CLOSED
    cb.record_failure()
    assert cb.state is BreakerState.OPEN
    assert not cb.acquire()


def test_failures_outside_the_window_are_forgotten():
    cb, clock = make(threshold=3, window=10)
    cb.record_failure()
    cb.record_failure()
    clock.t += 11
    cb.record_failure()
    assert cb.state is BreakerState.CLOSED


def test_half_open_after_cooldown_allows_a_single_probe():
    cb, clock = make(cooldown=5)
    for _ in range(3):
        cb.record_failure()
    clock.t += 4.9
    assert cb.state is BreakerState.OPEN
    clock.t += 0.2
    assert cb.state is BreakerState.HALF_OPEN
    assert cb.acquire()  # the probe
    assert not cb.acquire()  # everyone else waits for its verdict
    assert not cb.can_attempt()


def test_successful_probe_closes():
    cb, clock = make()
    for _ in range(3):
        cb.record_failure()
    clock.t += 6
    assert cb.acquire()
    cb.record_success()
    assert cb.state is BreakerState.CLOSED
    assert cb.acquire() and cb.acquire()


def test_failed_probe_reopens_for_a_full_cooldown():
    cb, clock = make(cooldown=5)
    for _ in range(3):
        cb.record_failure()
    clock.t += 6
    assert cb.acquire()
    cb.record_failure()
    assert cb.state is BreakerState.OPEN
    clock.t += 4
    assert cb.state is BreakerState.OPEN
    clock.t += 1.5
    assert cb.state is BreakerState.HALF_OPEN


def test_released_probe_lets_another_through():
    cb, clock = make()
    for _ in range(3):
        cb.record_failure()
    clock.t += 6
    assert cb.acquire()
    cb.release_probe()  # e.g. the client hung up before the backend answered
    assert cb.acquire()


def test_success_while_closed_does_not_reset_window():
    cb, _ = make(threshold=3)
    cb.record_failure()
    cb.record_failure()
    cb.record_success()
    cb.record_failure()
    assert cb.state is BreakerState.OPEN


def test_snapshot():
    cb, clock = make(cooldown=5)
    assert cb.snapshot()["state"] == "closed"
    for _ in range(3):
        cb.record_failure()
    clock.t += 2
    snap = cb.snapshot()
    assert snap["state"] == "open"
    assert snap["open_for_s"] == 3.0
