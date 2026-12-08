"""The Lua token bucket, run inside fakeredis's embedded Lua interpreter."""

from __future__ import annotations

import asyncio

import fakeredis
import pytest

from gateway.ratelimit.limiter import Limits, RateLimiter


@pytest.fixture
async def redis():
    r = fakeredis.FakeAsyncRedis()
    yield r
    await r.aclose()


async def test_allows_up_to_request_capacity_then_rejects(redis):
    limiter = RateLimiter(redis)
    limits = Limits(requests_per_minute=5, tokens_per_minute=1_000_000)
    results = [await limiter.check("k1", limits, estimated_tokens=1) for _ in range(6)]
    assert [r.allowed for r in results] == [True] * 5 + [False]
    rejected = results[-1]
    assert rejected.limited_by == "requests"
    # 5 per minute = one every 12 s; the bucket is empty, so the next token is ~12 s away.
    assert 11_000 <= rejected.retry_after_ms <= 12_000
    assert rejected.retry_after_s == 12


async def test_token_budget_limits_independently(redis):
    limiter = RateLimiter(redis)
    limits = Limits(requests_per_minute=1000, tokens_per_minute=100)
    assert (await limiter.check("k", limits, estimated_tokens=60)).allowed
    d = await limiter.check("k", limits, estimated_tokens=60)
    assert not d.allowed
    assert d.limited_by == "tokens"
    assert d.tokens_left == 40


async def test_rejected_request_takes_nothing(redis):
    """Both buckets are checked before either is decremented."""
    limiter = RateLimiter(redis)
    limits = Limits(requests_per_minute=10, tokens_per_minute=100)
    first = await limiter.check("k", limits, estimated_tokens=100)  # drains the token bucket
    assert first.allowed and first.requests_left == 9
    for _ in range(3):
        rejected = await limiter.check("k", limits, estimated_tokens=50)
        assert not rejected.allowed
        # The request bucket was not charged for the rejected calls.
        assert rejected.requests_left == 9


async def test_oversized_request_passes_on_full_bucket(redis):
    limiter = RateLimiter(redis)
    limits = Limits(requests_per_minute=10, tokens_per_minute=100)
    d = await limiter.check("k", limits, estimated_tokens=10_000)
    assert d.allowed  # clamped to capacity, otherwise it could never succeed
    assert d.tokens_left == 0


async def test_charge_creates_debt_that_blocks_until_repaid(redis):
    limiter = RateLimiter(redis)
    limits = Limits(requests_per_minute=100, tokens_per_minute=1000)
    assert (await limiter.check("k", limits, estimated_tokens=10)).allowed
    await limiter.charge("k", limits, 1500)  # completion was much larger than the estimate
    d = await limiter.check("k", limits, estimated_tokens=1)
    assert not d.allowed
    assert d.tokens_left < 0
    assert d.limited_by == "tokens"


async def test_bucket_refills_over_time(redis):
    limiter = RateLimiter(redis)
    limits = Limits(requests_per_minute=1000, tokens_per_minute=6000)  # tokens refill at 100/s
    assert (await limiter.check("k", limits, estimated_tokens=6000)).allowed  # empty the bucket
    assert not (await limiter.check("k", limits, estimated_tokens=50)).allowed
    await asyncio.sleep(0.7)  # ~70 tokens' worth
    assert (await limiter.check("k", limits, estimated_tokens=50)).allowed


async def test_keys_are_isolated(redis):
    limiter = RateLimiter(redis)
    limits = Limits(requests_per_minute=1, tokens_per_minute=1000)
    assert (await limiter.check("a", limits, 1)).allowed
    assert not (await limiter.check("a", limits, 1)).allowed
    assert (await limiter.check("b", limits, 1)).allowed


async def test_concurrent_checks_never_overshoot(redis):
    limiter = RateLimiter(redis)
    limits = Limits(requests_per_minute=50, tokens_per_minute=10**6)
    results = await asyncio.gather(*(limiter.check("k", limits, 1) for _ in range(200)))
    assert sum(r.allowed for r in results) == 50
