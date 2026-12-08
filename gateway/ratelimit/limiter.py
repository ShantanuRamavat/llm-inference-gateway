"""Distributed per-key rate limiting on Redis (requests/min and tokens/min token buckets)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from redis.asyncio import Redis

from gateway.telemetry import metrics

LUA_SCRIPT = (Path(__file__).parent / "token_bucket.lua").read_text(encoding="utf-8")


@dataclass(frozen=True, slots=True)
class Limits:
    requests_per_minute: int
    tokens_per_minute: int


@dataclass(frozen=True, slots=True)
class Decision:
    allowed: bool
    retry_after_ms: int
    requests_left: int
    tokens_left: int
    limited_by: str | None

    @property
    def retry_after_s(self) -> int:
        """Whole seconds for the Retry-After header (rounded up, at least 1)."""
        return max(1, math.ceil(self.retry_after_ms / 1000))


class RateLimiter:
    def __init__(self, redis: Redis, prefix: str = "rl") -> None:
        self.redis = redis
        self.prefix = prefix
        # register_script uses EVALSHA and falls back to EVAL (loading the script) on NOSCRIPT.
        self._script = redis.register_script(LUA_SCRIPT)

    def _keys(self, key_id: str) -> list[str]:
        # The hash tag {key_id} keeps both buckets in one Redis Cluster slot.
        return [f"{self.prefix}:{{{key_id}}}:req", f"{self.prefix}:{{{key_id}}}:tok"]

    async def _call(self, key_id: str, limits: Limits, requests: int, tokens: int, mode: str) -> Decision:
        rpm, tpm = limits.requests_per_minute, limits.tokens_per_minute
        res = await self._script(
            keys=self._keys(key_id),
            args=[rpm, rpm / 60_000, tpm, tpm / 60_000, requests, tokens, mode],
        )
        allowed, retry_ms, req_left, tok_left, limited_by = res
        if isinstance(limited_by, bytes):
            limited_by = limited_by.decode()
        return Decision(
            allowed=bool(int(allowed)),
            retry_after_ms=int(retry_ms),
            requests_left=int(req_left),
            tokens_left=int(tok_left),
            limited_by=limited_by or None,
        )

    async def check(self, key_id: str, limits: Limits, estimated_tokens: int) -> Decision:
        """Take one request and the estimated prompt tokens, atomically, from both buckets."""
        decision = await self._call(key_id, limits, 1, max(0, estimated_tokens), "take")
        if not decision.allowed:
            metrics.RATE_LIMITED.labels(limit=decision.limited_by or "unknown").inc()
        return decision

    async def charge(self, key_id: str, limits: Limits, tokens: int) -> None:
        """Charge tokens learned after the fact (completion tokens, or a prompt estimate correction)."""
        if tokens > 0:
            await self._call(key_id, limits, 0, tokens, "charge")
