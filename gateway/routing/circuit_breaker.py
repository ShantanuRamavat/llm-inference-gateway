"""Per-backend circuit breaker: closed -> open after N failures in a window -> half-open probe -> closed.

State is per replica on purpose. Every replica sees enough traffic to detect an outage within a
few requests, and sharing breaker state through Redis would put a network hop in front of every call
and couple replicas' failure modes. The cost is each replica pays its own N failures to trip.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from enum import IntEnum

from gateway.config import BreakerConfig
from gateway.telemetry import metrics


class BreakerState(IntEnum):
    CLOSED = 0
    HALF_OPEN = 1
    OPEN = 2


class CircuitBreaker:
    def __init__(self, name: str, cfg: BreakerConfig, clock: Callable[[], float] = time.monotonic) -> None:
        self.name = name
        self.cfg = cfg
        self.clock = clock
        self._state = BreakerState.CLOSED
        self._failures: deque[float] = deque()
        self._opened_at = 0.0
        self._probe_in_flight = False
        self._publish()

    def _publish(self) -> None:
        metrics.BREAKER_STATE.labels(backend=self.name).set(int(self._state))

    def _transition(self, state: BreakerState) -> None:
        if state is not self._state:
            self._state = state
            self._publish()

    @property
    def state(self) -> BreakerState:
        # Open breakers become half-open lazily, on the first look after the cooldown.
        if self._state is BreakerState.OPEN and self.clock() - self._opened_at >= self.cfg.cooldown_s:
            self._transition(BreakerState.HALF_OPEN)
            self._probe_in_flight = False
        return self._state

    def can_attempt(self) -> bool:
        """Read-only check used for routing decisions."""
        state = self.state
        if state is BreakerState.CLOSED:
            return True
        return state is BreakerState.HALF_OPEN and not self._probe_in_flight

    def acquire(self) -> bool:
        """Claim permission to send one request. In half-open state only one probe is allowed at a time."""
        state = self.state
        if state is BreakerState.CLOSED:
            return True
        if state is BreakerState.HALF_OPEN and not self._probe_in_flight:
            self._probe_in_flight = True
            return True
        return False

    def record_success(self) -> None:
        if self._state is not BreakerState.CLOSED:
            self._failures.clear()
            self._probe_in_flight = False
            self._transition(BreakerState.CLOSED)

    def record_failure(self) -> None:
        now = self.clock()
        if self.state is BreakerState.HALF_OPEN:
            self._trip(now)  # the probe failed: straight back to open for another cooldown
            return
        self._failures.append(now)
        while self._failures and now - self._failures[0] > self.cfg.window_s:
            self._failures.popleft()
        if len(self._failures) >= self.cfg.failure_threshold:
            self._trip(now)

    def release_probe(self) -> None:
        """A half-open probe ended without a verdict (e.g. client cancelled); let another one through."""
        self._probe_in_flight = False

    def _trip(self, now: float) -> None:
        self._opened_at = now
        self._failures.clear()
        self._probe_in_flight = False
        self._transition(BreakerState.OPEN)

    def snapshot(self) -> dict[str, object]:
        state = self.state
        return {
            "state": state.name.lower(),
            "recent_failures": len(self._failures),
            "open_for_s": round(max(0.0, self.cfg.cooldown_s - (self.clock() - self._opened_at)), 2)
            if state is BreakerState.OPEN
            else 0,
        }
