"""Usage recorder: requests enqueue rows; a background task writes them to PostgreSQL in batches.

Writing one row per request inline would add a DB round trip to every request's latency, and a slow
database would back up into the API. Here the hot path only does a non-blocking queue put.
"""

from __future__ import annotations

import asyncio
import contextlib

from gateway.storage.stores import UsageRow, UsageStore
from gateway.telemetry.logging import get_logger

log = get_logger(__name__)


class UsageRecorder:
    def __init__(
        self, store: UsageStore, flush_interval_s: float = 1.0, batch_size: int = 200, max_queue: int = 100_000
    ) -> None:
        self.store = store
        self.flush_interval_s = flush_interval_s
        self.batch_size = batch_size
        self.queue: asyncio.Queue[UsageRow] = asyncio.Queue(maxsize=max_queue)
        self._task: asyncio.Task[None] | None = None
        self._stopping = False
        self.dropped = 0

    def record(self, row: UsageRow) -> None:
        try:
            self.queue.put_nowait(row)
        except asyncio.QueueFull:
            # Losing a usage row beats blocking requests on a stuck database.
            self.dropped += 1

    async def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name="usage-recorder")

    async def _run(self) -> None:
        while not self._stopping:
            batch = await self._collect()
            if batch:
                await self._write(batch)

    async def _collect(self) -> list[UsageRow]:
        batch: list[UsageRow] = []
        try:
            first = await asyncio.wait_for(self.queue.get(), timeout=self.flush_interval_s)
        except TimeoutError:
            return batch
        batch.append(first)
        while len(batch) < self.batch_size:
            try:
                batch.append(self.queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        return batch

    async def _write(self, batch: list[UsageRow]) -> None:
        try:
            await self.store.insert_many(batch)
        except Exception:
            log.exception("usage_write_failed", rows=len(batch))

    async def flush(self) -> None:
        while not self.queue.empty():
            batch: list[UsageRow] = []
            while not self.queue.empty() and len(batch) < self.batch_size:
                batch.append(self.queue.get_nowait())
            await self._write(batch)

    async def stop(self) -> None:
        # Let the loop finish its current write (it wakes at least every flush_interval_s), then drain.
        self._stopping = True
        if self._task:
            try:
                await asyncio.wait_for(self._task, timeout=self.flush_interval_s + 5)
            except TimeoutError:
                self._task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._task
        await self.flush()
