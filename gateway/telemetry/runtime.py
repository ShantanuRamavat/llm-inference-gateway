"""Event-loop lag and GC pause monitoring: the two usual causes of latency spikes in an async service."""

from __future__ import annotations

import asyncio
import gc
import time
from typing import Any

from gateway.telemetry import metrics

_gc_started: float | None = None


def _gc_callback(phase: str, info: dict[str, Any]) -> None:
    global _gc_started
    if phase == "start":
        _gc_started = time.perf_counter()
    elif _gc_started is not None:
        metrics.GC_PAUSE.labels(str(info.get("generation", "?"))).observe(time.perf_counter() - _gc_started)
        _gc_started = None


def install_gc_monitor() -> None:
    if _gc_callback not in gc.callbacks:
        gc.callbacks.append(_gc_callback)


class LoopLagMonitor:
    """Sleeps `interval_s` in a loop and records how much later than requested each wake-up was.

    `lag_s` is an exponentially smoothed lag (time constant about interval_s / alpha = 250 ms): high
    enough to ignore one slow callback, quick enough to notice a saturated replica within a second.
    """

    def __init__(self, interval_s: float = 0.05, alpha: float = 0.2) -> None:
        self.interval_s = interval_s
        self.alpha = alpha
        self.lag_s = 0.0

    def observe(self, lag_s: float) -> None:
        metrics.EVENT_LOOP_LAG.observe(lag_s)
        self.lag_s += self.alpha * (lag_s - self.lag_s)

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            start = loop.time()
            await asyncio.sleep(self.interval_s)
            self.observe(max(0.0, loop.time() - start - self.interval_s))


def freeze_startup_heap() -> None:
    """Move everything allocated during startup (modules, schemas, ORM mappers, clients) into the GC's
    permanent generation. Full collections then scan only request-time objects: on this service that
    turned ~100 ms gen-2 pauses, which stall every in-flight request at once, into a few ms."""
    gc.collect()
    gc.freeze()
