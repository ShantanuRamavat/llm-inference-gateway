"""Dynamic micro-batching.

Callers `submit()` one item and await a Future. A background loop takes the first waiting item, then
keeps collecting until either `max_batch_size` items are in hand or `max_wait_ms` has passed since
that first item arrived, and sends the whole group to the model in one call. Each caller's Future
gets its own slice of the result.

Why it helps: a transformer forward pass over 32 short inputs costs little more than over 1, because
the GPU (or a vectorized CPU kernel) is underused at batch size 1. Batching trades up to
`max_wait_ms` of extra latency for a large throughput gain. Under light load the wait is the price;
under heavy load batches fill instantly and the wait is ~0.

Why it is not used for chat: vLLM already does continuous (iteration-level) batching on the GPU and
would just re-batch whatever we sent. For chat the gateway caps concurrency instead.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Generic, TypeVar

from gateway.errors import ServiceUnavailable
from gateway.telemetry import metrics

In = TypeVar("In")
Out = TypeVar("Out")

BatchFn = Callable[[list[In]], Awaitable[Sequence[Out]]]


@dataclass(slots=True)
class _Item(Generic[In, Out]):
    value: In
    future: asyncio.Future[Out]
    enqueued_at: float = field(default_factory=time.perf_counter)


class MicroBatcher(Generic[In, Out]):
    def __init__(
        self,
        name: str,
        fn: BatchFn[In, Out],
        *,
        max_batch_size: int = 32,
        max_wait_ms: float = 5.0,
        max_queue: int = 10_000,
        max_concurrent_batches: int = 1,
        enabled: bool = True,
    ) -> None:
        self.name = name
        self.fn = fn
        self.max_batch_size = max_batch_size
        self.max_wait_ms = max_wait_ms
        self.max_queue = max_queue
        # More than one batch in flight lets the next batch form while the model runs the current one.
        self._batch_slots = asyncio.Semaphore(max_concurrent_batches)
        self.max_concurrent_batches = max_concurrent_batches
        self.enabled = enabled
        self._queue: asyncio.Queue[_Item[In, Out]] = asyncio.Queue()
        self._loop_task: asyncio.Task[None] | None = None
        self._inflight: set[asyncio.Task[None]] = set()
        self._closed = False
        self._idle = True
        # Stats for /admin/backends and the benchmark script.
        self.batches = 0
        self.items = 0

    # -- lifecycle ------------------------------------------------------------------------------

    def start(self) -> None:
        if self._loop_task is None:
            self._loop_task = asyncio.create_task(self._run(), name=f"batcher-{self.name}")

    async def stop(self, drain: bool = True) -> None:
        """Stop accepting work; with drain=True finish everything already queued first."""
        self._closed = True
        if drain and self._loop_task is not None:
            # Wait until the loop has taken everything and is parked on an empty queue.
            while not (self._queue.empty() and self._idle):  # noqa: ASYNC110 - shutdown-only poll
                await asyncio.sleep(0.005)
        if self._loop_task:
            self._loop_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._loop_task
            self._loop_task = None
        if self._inflight:
            await asyncio.gather(*self._inflight, return_exceptions=True)
        while not self._queue.empty():  # drain=False: fail whatever is left
            item = self._queue.get_nowait()
            if not item.future.done():
                item.future.set_exception(ServiceUnavailable("batcher stopped"))

    def configure(
        self, *, max_batch_size: int | None = None, max_wait_ms: float | None = None, enabled: bool | None = None
    ) -> None:
        """Retune at runtime (used by the benchmark sweep via POST /admin/batchers/{name})."""
        if max_batch_size is not None:
            self.max_batch_size = max(1, max_batch_size)
        if max_wait_ms is not None:
            self.max_wait_ms = max(0.0, max_wait_ms)
        if enabled is not None:
            self.enabled = enabled

    # -- submit ---------------------------------------------------------------------------------

    async def submit(self, value: In) -> Out:
        if self._closed:
            raise ServiceUnavailable(f"batcher {self.name} is shutting down")
        if not self.enabled:
            # Batching off: one model call per item (the baseline in the benchmark).
            self._record_batch(1, [0.0])
            (result,) = await self.fn([value])
            return result
        if self._queue.qsize() >= self.max_queue:
            raise ServiceUnavailable(f"batcher {self.name} queue is full", headers={"Retry-After": "1"})
        future: asyncio.Future[Out] = asyncio.get_running_loop().create_future()
        self._queue.put_nowait(_Item(value, future))
        metrics.BATCH_QUEUE_DEPTH.labels(batcher=self.name).set(self._queue.qsize())
        return await future  # if the caller is cancelled, the item is skipped at dispatch time

    def submit_many(self, values: list[In]) -> Awaitable[list[Out]]:
        return asyncio.gather(*(self.submit(v) for v in values))

    # -- loop -----------------------------------------------------------------------------------

    async def _run(self) -> None:
        while True:
            # Take a batch slot *before* forming the batch. While every slot is busy running the
            # model, new items pile up in the queue, so the next batch comes out fuller: the batcher
            # adapts batch size to load on its own.
            await self._batch_slots.acquire()
            batch: list[_Item[In, Out]] = []
            try:
                self._idle = True
                batch.append(await self._queue.get())
                self._idle = False
                await self._fill(batch)
            except asyncio.CancelledError:
                self._batch_slots.release()
                for it in batch:  # don't leave callers of a half-formed batch hanging
                    if not it.future.done():
                        it.future.set_exception(ServiceUnavailable(f"batcher {self.name} stopped"))
                raise
            task = asyncio.create_task(self._dispatch(batch))  # _dispatch releases the slot
            self._inflight.add(task)
            task.add_done_callback(self._inflight.discard)

    async def _fill(self, batch: list[_Item[In, Out]]) -> None:
        """Grow the batch until it is full or the first item has waited max_wait_ms."""
        deadline = batch[0].enqueued_at + self.max_wait_ms / 1000.0
        while len(batch) < self.max_batch_size:
            try:  # whatever is already queued goes in without waiting...
                batch.append(self._queue.get_nowait())
                continue
            except asyncio.QueueEmpty:
                pass
            remaining = deadline - time.perf_counter()  # ...then wait only until the deadline
            if remaining <= 0:
                break
            try:
                batch.append(await asyncio.wait_for(self._queue.get(), timeout=remaining))
            except TimeoutError:
                break
        metrics.BATCH_QUEUE_DEPTH.labels(batcher=self.name).set(self._queue.qsize())

    async def _dispatch(self, batch: list[_Item[In, Out]]) -> None:
        try:
            live = [it for it in batch if not it.future.done()]  # skip callers that went away
            if not live:
                return
            now = time.perf_counter()
            self._record_batch(len(live), [now - it.enqueued_at for it in live])
            try:
                results = await self.fn([it.value for it in live])
                if len(results) != len(live):
                    raise RuntimeError(f"batch fn returned {len(results)} results for {len(live)} inputs")
            except BaseException as exc:
                for it in live:
                    if not it.future.done():
                        it.future.set_exception(exc if isinstance(exc, Exception) else RuntimeError(str(exc)))
                if not isinstance(exc, Exception):
                    raise
                return
            for it, res in zip(live, results, strict=True):
                if not it.future.done():
                    it.future.set_result(res)
        finally:
            self._batch_slots.release()

    def _record_batch(self, size: int, waits: list[float]) -> None:
        self.batches += 1
        self.items += size
        metrics.BATCH_SIZE.labels(batcher=self.name).observe(size)
        for w in waits:
            metrics.BATCH_QUEUE_WAIT.labels(batcher=self.name).observe(w)

    def snapshot(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "max_batch_size": self.max_batch_size,
            "max_wait_ms": self.max_wait_ms,
            "max_concurrent_batches": self.max_concurrent_batches,
            "queue_depth": self._queue.qsize(),
            "batches": self.batches,
            "items": self.items,
            "avg_batch_size": round(self.items / self.batches, 2) if self.batches else 0,
        }
