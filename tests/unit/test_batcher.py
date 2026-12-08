from __future__ import annotations

import asyncio
import time

import pytest

from gateway.batching.batcher import MicroBatcher
from gateway.errors import ServiceUnavailable


class Model:
    """Records every batch it is called with; optionally slow or failing."""

    def __init__(self, delay: float = 0.0, fail: bool = False) -> None:
        self.calls: list[list[int]] = []
        self.delay = delay
        self.fail = fail

    async def __call__(self, items: list[int]) -> list[int]:
        self.calls.append(list(items))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail:
            raise RuntimeError("model exploded")
        return [x * 10 for x in items]


async def test_full_batch_flushes_without_waiting():
    model = Model()
    b = MicroBatcher("t", model, max_batch_size=4, max_wait_ms=10_000)
    b.start()
    start = time.perf_counter()
    results = await asyncio.gather(*(b.submit(i) for i in range(4)))
    assert time.perf_counter() - start < 1.0  # far below max_wait_ms
    assert results == [0, 10, 20, 30]
    assert model.calls == [[0, 1, 2, 3]]
    await b.stop()


async def test_partial_batch_flushes_after_max_wait():
    model = Model()
    b = MicroBatcher("t", model, max_batch_size=32, max_wait_ms=30)
    b.start()
    start = time.perf_counter()
    results = await asyncio.gather(b.submit(1), b.submit(2))
    elapsed = time.perf_counter() - start
    assert results == [10, 20]
    assert model.calls == [[1, 2]]
    assert 0.02 <= elapsed < 0.5
    await b.stop()


async def test_overflow_splits_into_batches_of_max_size():
    model = Model()
    b = MicroBatcher("t", model, max_batch_size=8, max_wait_ms=5)
    b.start()
    results = await asyncio.gather(*(b.submit(i) for i in range(20)))
    assert results == [i * 10 for i in range(20)]
    assert sorted(len(c) for c in model.calls) == [4, 8, 8]
    await b.stop()


async def test_each_caller_gets_its_own_result_in_order():
    async def echo(items: list[str]) -> list[str]:
        return [s.upper() for s in items]

    b = MicroBatcher("t", echo, max_batch_size=16, max_wait_ms=5)
    b.start()
    words = [f"w{i}" for i in range(50)]
    results = await asyncio.gather(*(b.submit(w) for w in words))
    assert results == [w.upper() for w in words]
    await b.stop()


async def test_batch_failure_fails_every_caller_in_that_batch():
    b = MicroBatcher("t", Model(fail=True), max_batch_size=4, max_wait_ms=5)
    b.start()
    results = await asyncio.gather(*(b.submit(i) for i in range(3)), return_exceptions=True)
    assert all(isinstance(r, RuntimeError) for r in results)
    await b.stop()


async def test_wrong_result_count_is_an_error():
    async def bad(items: list[int]) -> list[int]:
        return items[:-1]

    b = MicroBatcher("t", bad, max_batch_size=4, max_wait_ms=1)
    b.start()
    results = await asyncio.gather(b.submit(1), b.submit(2), return_exceptions=True)
    assert all(isinstance(r, RuntimeError) for r in results)
    await b.stop()


async def test_cancelled_caller_is_dropped_from_its_batch():
    model = Model()
    b = MicroBatcher("t", model, max_batch_size=8, max_wait_ms=50)
    b.start()
    keep = asyncio.create_task(b.submit(1))
    gone = asyncio.create_task(b.submit(2))
    await asyncio.sleep(0.005)
    gone.cancel()
    assert await keep == 10
    assert model.calls == [[1]]
    await b.stop()


async def test_batches_fill_up_while_the_model_is_busy():
    """With one batch slot, items arriving during a slow forward pass form the next, larger batch."""
    model = Model(delay=0.05)
    b = MicroBatcher("t", model, max_batch_size=64, max_wait_ms=0, max_concurrent_batches=1)
    b.start()
    first = asyncio.create_task(b.submit(0))
    await asyncio.sleep(0.01)  # batch [0] is now running
    rest = [asyncio.create_task(b.submit(i)) for i in range(1, 11)]
    await asyncio.gather(first, *rest)
    assert model.calls[0] == [0]
    assert model.calls[1] == list(range(1, 11))
    await b.stop()


async def test_concurrent_batches_overlap():
    model = Model(delay=0.1)
    b = MicroBatcher("t", model, max_batch_size=2, max_wait_ms=0, max_concurrent_batches=4)
    b.start()
    start = time.perf_counter()
    await asyncio.gather(*(b.submit(i) for i in range(8)))
    assert time.perf_counter() - start < 0.3  # 4 batches of 2 ran in parallel, not 0.4 s in series
    await b.stop()


async def test_disabled_batcher_calls_model_once_per_item():
    model = Model()
    b = MicroBatcher("t", model, max_batch_size=32, max_wait_ms=50, enabled=False)
    results = await asyncio.gather(*(b.submit(i) for i in range(5)))
    assert results == [0, 10, 20, 30, 40]
    assert sorted(model.calls) == [[0], [1], [2], [3], [4]]


async def test_queue_limit_rejects_with_503():
    b = MicroBatcher("t", Model(delay=1), max_batch_size=1, max_wait_ms=0, max_queue=2)
    # Not started: nothing drains the queue.
    t1 = asyncio.create_task(b.submit(1))
    t2 = asyncio.create_task(b.submit(2))
    await asyncio.sleep(0)
    with pytest.raises(ServiceUnavailable):
        await b.submit(3)
    t1.cancel()
    t2.cancel()
    await asyncio.gather(t1, t2, return_exceptions=True)


async def test_stop_drains_queued_work_and_rejects_new_work():
    model = Model(delay=0.02)
    b = MicroBatcher("t", model, max_batch_size=4, max_wait_ms=5)
    b.start()
    tasks = [asyncio.create_task(b.submit(i)) for i in range(10)]
    await asyncio.sleep(0)
    await b.stop(drain=True)
    assert [t.result() for t in tasks] == [i * 10 for i in range(10)]
    with pytest.raises(ServiceUnavailable):
        await b.submit(99)


async def test_runtime_reconfiguration():
    model = Model()
    b = MicroBatcher("t", model, max_batch_size=2, max_wait_ms=5)
    b.start()
    b.configure(max_batch_size=8)
    await asyncio.gather(*(b.submit(i) for i in range(8)))
    assert model.calls == [list(range(8))]
    assert b.snapshot()["avg_batch_size"] == 8
    await b.stop()
