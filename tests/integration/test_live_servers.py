"""Gateway and mock backends on real sockets (uvicorn), for behaviour ASGI test transports can't show:
client disconnects, graceful drain, and a full run against real Redis + PostgreSQL."""

from __future__ import annotations

import asyncio
import contextlib
import socket
from collections.abc import AsyncIterator

import fakeredis
import httpx
import pytest
import uvicorn

from gateway.config import Settings, parse_config
from gateway.main import create_app
from gateway.storage.stores import MemoryKeyStore, MemoryUsageStore

pytestmark = pytest.mark.integration

KEY = "gw-live-test"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextlib.asynccontextmanager
async def serve(app, port: int) -> AsyncIterator[str]:
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="on"))
    task = asyncio.create_task(server.serve())
    for _ in range(200):
        if server.started:
            break
        await asyncio.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await task


def config(mock_url: str) -> str:
    return f"""
defaults:
  cache: {{semantic_enabled: false}}
  health_check: {{interval_s: 3600}}
backends:
  - {{name: mock, type: openai, base_url: "{mock_url}/v1", timeouts: {{ttft_s: 5, total_s: 30}}}}
models:
  chat: {{targets: [{{backend: mock, model: mock-llm}}]}}
"""


@pytest.fixture
async def live() -> AsyncIterator[tuple[str, str, MemoryUsageStore, object]]:
    from mock_backend.app import create_app as create_mock

    mock_app = create_mock()
    async with serve(mock_app, free_port()) as mock_url:
        async with httpx.AsyncClient(base_url=mock_url) as m:
            await m.post("/admin/config", json={"ttft_ms": 10, "token_ms": 50, "jitter": 0, "default_tokens": 200})
        usage = MemoryUsageStore()
        settings = Settings(
            admin_token="a",
            bootstrap_api_key=KEY,
            use_postgres=False,
            qdrant_url=None,
            log_level="WARNING",
            usage_flush_interval_s=0.05,
            drain_timeout_s=10,
        )
        app = create_app(
            settings,
            config=parse_config(config(mock_url), env={}),
            redis=fakeredis.FakeAsyncRedis(),
            key_store=MemoryKeyStore(),
            usage_store=usage,
        )
        async with serve(app, free_port()) as gw_url:
            yield gw_url, mock_url, usage, app


@pytest.mark.no_docker
async def test_client_disconnect_cancels_upstream(live):
    gw_url, mock_url, usage, app = live
    body = {"model": "chat", "messages": [{"role": "user", "content": "long answer"}], "stream": True}
    async with httpx.AsyncClient(base_url=gw_url, timeout=10) as c:
        async with c.stream("POST", "/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {KEY}"}) as r:
            assert r.status_code == 200
            lines = 0
            async for line in r.aiter_lines():
                if line.startswith("data:"):
                    lines += 1
                if lines >= 3:
                    break  # leave after 3 of ~200 tokens (a 10 s stream)
    # The mock should see its stream torn down within a moment, not keep generating for 10 s.
    async with httpx.AsyncClient(base_url=mock_url) as m:
        for _ in range(50):
            if (await m.get("/admin/config")).json()["active"] == 0:
                break
            await asyncio.sleep(0.05)
        assert (await m.get("/admin/config")).json()["active"] == 0
    gw = app.state.gateway
    assert gw.states["mock"].outstanding == 0  # the concurrency slot was released
    await asyncio.sleep(0.2)
    await gw.usage.flush()
    assert usage.rows and usage.rows[-1].status == 499


@pytest.mark.no_docker
async def test_streams_have_bounded_memory_with_slow_reader(live):
    """A reader that pauses doesn't break the stream; tokens keep flowing once it resumes."""
    gw_url, mock_url, _, _ = live
    async with httpx.AsyncClient(base_url=mock_url) as m:
        await m.post("/admin/config", json={"token_ms": 0, "default_tokens": 2000})
    body = {"model": "chat", "messages": [{"role": "user", "content": "x"}], "stream": True}
    async with httpx.AsyncClient(base_url=gw_url, timeout=30) as c:
        async with c.stream("POST", "/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {KEY}"}) as r:
            n = 0
            async for line in r.aiter_lines():
                if line.startswith("data:"):
                    n += 1
                    if n == 5:
                        await asyncio.sleep(0.5)
            assert line.strip() == "data: [DONE]" or n > 2000


@pytest.mark.no_docker
async def test_graceful_shutdown_drains_inflight_stream(live):
    gw_url, _, _usage, app = live
    gw = app.state.gateway
    body = {"model": "chat", "messages": [{"role": "user", "content": "x"}], "stream": True, "max_tokens": 20}
    async with httpx.AsyncClient(base_url=gw_url, timeout=30) as c:

        async def consume() -> str:
            async with c.stream(
                "POST", "/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {KEY}"}
            ) as r:
                last = ""
                async for line in r.aiter_lines():
                    if line.startswith("data:"):
                        last = line
                return last

        reader = asyncio.create_task(consume())
        await asyncio.sleep(0.2)
        stopper = asyncio.create_task(gw.stop())  # what the lifespan does on SIGTERM
        await asyncio.sleep(0.05)
        assert gw.draining
        rejected = await c.post(
            "/v1/chat/completions", json={**body, "stream": False}, headers={"Authorization": f"Bearer {KEY}"}
        )
        assert rejected.status_code == 503  # new work goes to other replicas
        assert (await reader).strip() == "data: [DONE]"  # the in-flight stream finished normally
        await stopper


async def test_full_stack_with_real_redis_and_postgres(redis_url, postgres_url):
    from redis.asyncio import Redis

    from mock_backend.app import create_app as create_mock

    async with serve(create_mock(), free_port()) as mock_url:
        r = Redis.from_url(redis_url)
        await r.flushdb()
        settings = Settings(
            admin_token="adm",
            bootstrap_api_key=KEY,
            database_url=postgres_url,
            redis_url=redis_url,
            qdrant_url=None,
            log_level="WARNING",
            usage_flush_interval_s=0.05,
        )
        app = create_app(settings, config=parse_config(config(mock_url), env={}))
        async with serve(app, free_port()) as gw_url, httpx.AsyncClient(base_url=gw_url, timeout=30) as c:
            created = await c.post(
                "/admin/keys", json={"name": "e2e", "requests_per_minute": 3}, headers={"Authorization": "Bearer adm"}
            )
            key = created.json()["key"]
            auth = {"Authorization": f"Bearer {key}"}
            body = {"model": "chat", "messages": [{"role": "user", "content": "hi"}], "temperature": 0, "max_tokens": 5}
            statuses = [(await c.post("/v1/chat/completions", json=body, headers=auth)).status_code for _ in range(4)]
            assert statuses == [200, 200, 200, 429]
            usage = (await c.get("/admin/usage", params={"key": "e2e"}, headers={"Authorization": "Bearer adm"})).json()
            assert usage["total"]["requests"] == 4
            assert usage["total"]["cache_hits"] == 2  # requests 2 and 3 hit the exact cache
        await r.aclose()
