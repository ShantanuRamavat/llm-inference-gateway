"""Against real Redis and PostgreSQL containers."""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from redis.asyncio import Redis

from gateway.auth.service import AuthService
from gateway.errors import Unauthorized
from gateway.ratelimit.limiter import Limits, RateLimiter
from gateway.storage.stores import Database, SqlKeyStore, SqlUsageStore, UsageRow

pytestmark = pytest.mark.integration


@pytest.fixture
async def redis(redis_url):
    r = Redis.from_url(redis_url)
    await r.flushdb()
    yield r
    await r.aclose()


@pytest.fixture
async def db(postgres_url):
    database = Database(postgres_url)
    await database.create_schema()
    yield database
    await database.close()


async def test_rate_limit_holds_across_replicas(redis_url, redis):
    """Three 'replicas' (separate connection pools, as separate processes would have) hammer one key
    concurrently. The Lua script is atomic, so the combined admits never exceed the bucket."""
    replicas = [RateLimiter(Redis.from_url(redis_url)) for _ in range(3)]
    limits = Limits(requests_per_minute=100, tokens_per_minute=10**9)

    async def burst(limiter: RateLimiter) -> int:
        results = await asyncio.gather(*(limiter.check("shared-key", limits, 1) for _ in range(100)))
        return sum(r.allowed for r in results)

    start = asyncio.get_running_loop().time()
    admitted = sum(await asyncio.gather(*(burst(r) for r in replicas)))
    elapsed = asyncio.get_running_loop().time() - start
    # Capacity 100 plus whatever refilled during the burst (100/min = 1.67/s).
    assert 100 <= admitted <= 100 + int(elapsed * 100 / 60) + 1
    for r in replicas:
        await r.redis.aclose()


async def test_buckets_expire(redis):
    limiter = RateLimiter(redis)
    await limiter.check("exp", Limits(60_000, 60_000), 1)
    ttl = await redis.pttl("rl:{exp}:req")
    assert 0 < ttl <= 2000  # refills in ~1 ms, so the key lives ~1 s past that


async def test_key_store_and_auth_cache(db, redis):
    auth = AuthService(SqlKeyStore(db), redis, cache_ttl_s=60)
    key, info = await auth.create_key(f"svc-{uuid.uuid4().hex[:6]}", rpm=10, tpm=1000)
    got = await auth.authenticate(key)
    assert got.id == info.id and got.requests_per_minute == 10
    assert await redis.exists(f"auth:{__import__('hashlib').sha256(key.encode()).hexdigest()}")
    assert await auth.revoke(info.id)
    with pytest.raises(Unauthorized):
        await auth.authenticate(key)  # revocation clears the shared cache: immediate on all replicas
    with pytest.raises(Unauthorized):
        await auth.authenticate("gw-does-not-exist")


async def test_usage_summary(db, redis):
    auth = AuthService(SqlKeyStore(db), redis)
    _, info = await auth.create_key("usage-test")
    store = SqlUsageStore(db)
    now = datetime.now(UTC)

    def row(model: str, status: int = 200, cache: str = "miss", when: datetime = now) -> UsageRow:
        return UsageRow(
            key_id=info.id,
            request_id=uuid.uuid4().hex,
            route="chat",
            model=model,
            backend="b",
            status=status,
            prompt_tokens=10,
            completion_tokens=5,
            latency_ms=100.0,
            ttft_ms=20.0,
            cost_usd=0.001,
            cache=cache,
            created_at=when,
        )

    await store.insert_many(
        [
            row("a"),
            row("a", cache="exact"),
            row("a", status=502),
            row("b"),
            row("b", when=now - timedelta(days=2)),
        ]
    )
    s = await store.summary(info.id, since=now - timedelta(days=1))
    assert s["total"]["requests"] == 4
    assert s["total"]["cache_hits"] == 1
    assert s["total"]["errors"] == 1
    assert s["total"]["prompt_tokens"] == 40
    by_model = {m["model"]: m for m in s["by_model"]}
    assert by_model["a"]["requests"] == 3
    assert (await store.summary(info.id, since=None))["total"]["requests"] == 5
