"""Shared fixtures: a full gateway wired to in-process mock backends.

Nothing here needs Docker: Redis is fakeredis, Qdrant runs in-memory, keys/usage use the in-memory
stores, and the backends are the real mock and classifier apps reached through httpx's ASGI transport.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import fakeredis
import httpx
import pytest
from asgi_lifespan import LifespanManager

from gateway.config import Settings, parse_config
from gateway.core import Gateway
from gateway.main import create_app
from gateway.storage.stores import MemoryKeyStore, MemoryUsageStore

ADMIN = "test-admin"
API_KEY = "gw-test-key"

TEST_CONFIG = """
defaults:
  rate_limit: {requests_per_minute: 10000, tokens_per_minute: 10000000}
  cache: {semantic_enabled: true, semantic_threshold: 0.9, semantic_embedding_model: embed}
  retry: {max_attempts: 3, base_backoff_ms: 1, max_backoff_ms: 5}
  circuit_breaker: {failure_threshold: 3, window_s: 30, cooldown_s: 60}
  health_check: {interval_s: 3600, timeout_s: 1, unhealthy_after: 1}
backends:
  - {name: mock-a, type: openai, base_url: "http://mock-a/v1",
     timeouts: {connect_s: 1, ttft_s: 0.5, total_s: 5}, pricing: {input_per_1m: 1.0, output_per_1m: 2.0}}
  - {name: mock-b, type: openai, base_url: "http://mock-b/v1",
     timeouts: {connect_s: 1, ttft_s: 0.5, total_s: 5}, pricing: {input_per_1m: 1.0, output_per_1m: 2.0}}
  - name: worker
    type: classifier
    base_url: "http://worker"
    batching: {enabled: true, max_batch_size: 16, max_wait_ms: 20, max_concurrent_batches: 1}
models:
  chat: {kind: chat, strategy: priority, targets: [{backend: mock-a, model: mock-llm}, {backend: mock-b, model: mock-llm}]}
  chat-lo: {kind: chat, strategy: least_outstanding,
            targets: [{backend: mock-a, model: mock-llm}, {backend: mock-b, model: mock-llm}]}
  inclination: {kind: classify, targets: [{backend: worker, model: inclination}]}
  embed: {kind: embeddings, targets: [{backend: worker, model: minilm}]}
"""


@dataclass
class Harness:
    client: httpx.AsyncClient
    gateway: Gateway
    mock_a: httpx.AsyncClient  # direct handles on the mocks, for chaos knobs
    mock_b: httpx.AsyncClient
    worker: httpx.AsyncClient
    usage: MemoryUsageStore

    async def settle(self) -> None:
        """Wait for background work (semantic cache writes) started by earlier requests."""
        import asyncio

        if self.gateway._side_tasks:
            await asyncio.wait(self.gateway._side_tasks, timeout=5)

    @property
    def auth(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {API_KEY}"}

    @property
    def admin(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {ADMIN}"}

    async def chat(
        self, content: str = "hi", model: str = "chat", headers: dict[str, str] | None = None, **kw: Any
    ) -> httpx.Response:
        body = {"model": model, "messages": [{"role": "user", "content": content}], **kw}
        return await self.client.post("/v1/chat/completions", json=body, headers=headers or self.auth)


def parse_sse(text: str) -> list[Any]:
    events = []
    for block in text.strip().split("\n\n"):
        line = block.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        events.append(data if data == "[DONE]" else json.loads(data))
    return events


@pytest.fixture
async def harness() -> AsyncIterator[Harness]:
    from qdrant_client import AsyncQdrantClient

    from classifier.app import create_app as create_worker
    from mock_backend.app import create_app as create_mock

    mock_a_app, mock_b_app, worker_app = create_mock(), create_mock(), create_worker()
    clients = {
        "mock-a": httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mock_a_app, raise_app_exceptions=False), base_url="http://mock-a/v1"
        ),
        "mock-b": httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mock_b_app, raise_app_exceptions=False), base_url="http://mock-b/v1"
        ),
        "worker": httpx.AsyncClient(transport=httpx.ASGITransport(app=worker_app), base_url="http://worker"),
    }
    knobs = {"ttft_ms": 1, "token_ms": 0, "jitter": 0, "default_tokens": 12}
    mock_a = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_a_app), base_url="http://mock-a")
    mock_b = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_b_app), base_url="http://mock-b")
    worker = httpx.AsyncClient(transport=httpx.ASGITransport(app=worker_app), base_url="http://worker")
    for m in (mock_a, mock_b):
        await m.post("/admin/config", json=knobs)

    usage = MemoryUsageStore()
    redis = fakeredis.FakeAsyncRedis()
    qdrant = AsyncQdrantClient(":memory:")
    settings = Settings(
        admin_token=ADMIN,
        bootstrap_api_key=API_KEY,
        use_postgres=False,
        log_json=False,
        log_level="WARNING",
        qdrant_url=None,
        usage_flush_interval_s=0.05,
    )
    app = create_app(
        settings,
        config=parse_config(TEST_CONFIG, env={}),
        redis=redis,
        key_store=MemoryKeyStore(),
        usage_store=usage,
        qdrant=qdrant,
        http_clients=clients,
    )
    async with LifespanManager(app):
        gw: Gateway = app.state.gateway
        if gw.cache.semantic is not None:  # wait for the Qdrant collection
            for _ in range(200):
                if gw.cache.semantic._ready:
                    break
                await __import__("asyncio").sleep(0.01)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as client:
            yield Harness(client, gw, mock_a, mock_b, worker, usage)
    for c in (mock_a, mock_b, worker):
        await c.aclose()
    await redis.aclose()
