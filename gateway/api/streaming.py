"""A StreamingResponse that cancels the stream the moment the client disconnects.

Starlette's built-in StreamingResponse may only notice a disconnect on the next failed write, and
uses level-triggered anyio cancellation that can interrupt cleanup awaits. Here the stream runs as
a plain asyncio task next to a disconnect watcher: whichever finishes first wins, and the stream is
cancelled exactly once, so its `finally:` block can close the upstream request and record usage.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping

from starlette.responses import StreamingResponse
from starlette.types import Receive, Scope, Send


class DisconnectAwareStreamingResponse(StreamingResponse):
    def __init__(
        self,
        content: AsyncIterator[bytes],
        *,
        status_code: int = 200,
        headers: Mapping[str, str] | None = None,
        media_type: str = "text/event-stream",
        on_abandon: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        super().__init__(content, status_code=status_code, headers=headers, media_type=media_type)
        self._iterator = content
        self._on_abandon = on_abandon

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def stream() -> None:
            await send({"type": "http.response.start", "status": self.status_code, "headers": self.raw_headers})
            async for chunk in self._iterator:
                # `send` returns once the server has accepted the bytes; uvicorn pauses here when
                # the socket's write buffer is full, so a slow reader slows the upstream read too
                # instead of making the gateway buffer the whole response in memory.
                await send({"type": "http.response.body", "body": chunk, "more_body": True})
            await send({"type": "http.response.body", "body": b"", "more_body": False})

        async def watch_disconnect() -> None:
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return

        stream_task = asyncio.create_task(stream())
        watch_task = asyncio.create_task(watch_disconnect())
        try:
            done, _ = await asyncio.wait({stream_task, watch_task}, return_when=asyncio.FIRST_COMPLETED)
            if stream_task not in done:
                stream_task.cancel()
            watch_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, OSError):
                await stream_task
            with contextlib.suppress(asyncio.CancelledError):
                await watch_task
        finally:
            for task in (stream_task, watch_task):
                if not task.done():
                    task.cancel()
                    with contextlib.suppress(BaseException):
                        await task
            closer = getattr(self._iterator, "aclose", None)
            if closer is not None:
                with contextlib.suppress(Exception):
                    await closer()
            if self._on_abandon is not None:
                await self._on_abandon()
