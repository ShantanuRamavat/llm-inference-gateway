import asyncio
import gc
import time

from gateway.telemetry import metrics
from gateway.telemetry.runtime import LoopLagMonitor, install_gc_monitor


def _sample(histogram, suffix: str, **labels) -> float:
    for metric in histogram.collect():
        for sample in metric.samples:
            if sample.name.endswith(suffix) and all(sample.labels.get(k) == v for k, v in labels.items()):
                return sample.value
    return 0.0


def _count(histogram, **labels) -> float:
    return _sample(histogram, "_count", **labels)


def test_smoothed_lag_ignores_one_slow_tick_but_tracks_sustained_lag():
    m = LoopLagMonitor(alpha=0.2)
    m.observe(0.2)  # one 200 ms hiccup
    assert m.lag_s < 0.1
    for _ in range(20):
        m.observe(0.2)
    assert 0.19 < m.lag_s <= 0.2


async def test_monitor_measures_a_blocked_loop():
    m = LoopLagMonitor(interval_s=0.01)
    lag_before = _sample(metrics.EVENT_LOOP_LAG, "_sum")
    task = asyncio.create_task(m.run())
    await asyncio.sleep(0.03)
    time.sleep(0.15)  # noqa: ASYNC251 - deliberately block the loop, like a CPU-bound callback
    await asyncio.sleep(0.03)
    task.cancel()
    assert _sample(metrics.EVENT_LOOP_LAG, "_sum") - lag_before >= 0.1
    assert m.lag_s > 0.01


def test_gc_pauses_are_recorded():
    install_gc_monitor()
    install_gc_monitor()  # idempotent
    before = _count(metrics.GC_PAUSE, generation="2")
    gc.collect()
    assert _count(metrics.GC_PAUSE, generation="2") == before + 1
