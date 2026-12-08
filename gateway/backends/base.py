"""Backend adapter interface. Every adapter speaks OpenAI shapes to the rest of the gateway."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx

from gateway.config import BackendConfig
from gateway.errors import UpstreamError, UpstreamTimeout
from gateway.schemas import ChatCompletionRequest


@dataclass(slots=True)
class ChatResult:
    content: str
    finish_reason: str
    prompt_tokens: int | None
    completion_tokens: int | None
    raw: dict[str, Any] | None = None  # full upstream body, returned as-is when present


@dataclass(slots=True)
class StreamEvent:
    """One upstream chunk, already in OpenAI chat.completion.chunk shape."""

    chunk: dict[str, Any] | None
    text: str = ""
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None


class Backend:
    """Base adapter. Methods a backend doesn't support raise a non-retryable UpstreamError."""

    def __init__(self, cfg: BackendConfig, client: httpx.AsyncClient | None = None) -> None:
        self.cfg = cfg
        headers = {"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else {}
        self.client = client or httpx.AsyncClient(
            base_url=cfg.base_url,
            headers=headers,
            timeout=httpx.Timeout(
                connect=cfg.timeouts.connect_s,
                # Read timeout bounds the gap between bytes. TTFT and total deadlines are enforced
                # by the executor with asyncio timeouts, which also cover slow-drip responses.
                read=cfg.timeouts.total_s,
                write=10.0,
                pool=cfg.max_queue_wait_s,
            ),
            limits=httpx.Limits(max_connections=cfg.max_concurrency + 8, max_keepalive_connections=cfg.max_concurrency),
        )

    @property
    def name(self) -> str:
        return self.cfg.name

    async def chat(self, req: ChatCompletionRequest, model: str) -> ChatResult:
        raise UpstreamError(f"{self.name} does not serve chat", retryable=False, kind="unsupported")

    def stream_chat(self, req: ChatCompletionRequest, model: str) -> AsyncIterator[StreamEvent]:
        raise UpstreamError(f"{self.name} does not serve chat", retryable=False, kind="unsupported")

    async def embed(self, inputs: list[str], model: str) -> list[list[float]]:
        raise UpstreamError(f"{self.name} does not serve embeddings", retryable=False, kind="unsupported")

    async def classify(self, inputs: list[str], model: str) -> list[dict[str, Any]]:
        raise UpstreamError(f"{self.name} does not serve classification", retryable=False, kind="unsupported")

    async def health(self) -> None:
        """Raise if the backend is unhealthy."""
        resp = await self.client.get(self.cfg.health_path, timeout=5.0)
        if resp.status_code >= 400:
            raise UpstreamError(f"health check returned {resp.status_code}")

    async def aclose(self) -> None:
        await self.client.aclose()


def raise_for_upstream(resp: httpx.Response, backend: str, body: bytes | None = None) -> None:
    if resp.status_code < 400:
        return
    detail = (body if body is not None else resp.content)[:300].decode(errors="replace")
    status = resp.status_code
    # 408/409/429 and 5xx may succeed elsewhere or later; other 4xx are the client's fault.
    retryable = status >= 500 or status in (408, 409, 429)
    kind = "http_5xx" if status >= 500 else "http_4xx"
    raise UpstreamError(f"{backend} returned HTTP {status}: {detail}", retryable=retryable, status=status, kind=kind)


def translate_httpx_error(exc: httpx.HTTPError, backend: str) -> UpstreamError:
    if isinstance(exc, httpx.ConnectTimeout | httpx.PoolTimeout):
        return UpstreamTimeout(f"{backend}: connect timeout", kind="connect")
    if isinstance(exc, httpx.TimeoutException):
        return UpstreamTimeout(f"{backend}: read timeout", kind="timeout")
    if isinstance(exc, httpx.ConnectError):
        return UpstreamError(f"{backend}: connection failed ({exc})", kind="connect")
    return UpstreamError(f"{backend}: {type(exc).__name__}: {exc}", kind="protocol")
