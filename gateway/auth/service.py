"""API key auth: SHA-256 hashed keys in PostgreSQL, with a short-lived Redis cache in front.

Keys are high-entropy random tokens, so a plain (unsalted) SHA-256 is the right tool here. Slow
password hashes like bcrypt protect low-entropy secrets and would add ~100 ms to every request.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import uuid

from redis.asyncio import Redis

from gateway.errors import Unauthorized
from gateway.storage.stores import KeyInfo, KeyStore

KEY_PREFIX = "gw-"
_NEGATIVE = "__invalid__"


def generate_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(32)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def parse_bearer(authorization: str | None, x_api_key: str | None = None) -> str:
    if x_api_key:
        return x_api_key.strip()
    if not authorization:
        raise Unauthorized("Missing API key. Send 'Authorization: Bearer <key>'.")
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise Unauthorized("Malformed Authorization header. Expected 'Bearer <key>'.")
    return token.strip()


class AuthService:
    def __init__(self, store: KeyStore, redis: Redis, cache_ttl_s: int = 60) -> None:
        self.store = store
        self.redis = redis
        self.cache_ttl_s = cache_ttl_s

    @staticmethod
    def _cache_key(key_hash: str) -> str:
        return f"auth:{key_hash}"

    async def authenticate(self, key: str) -> KeyInfo:
        key_hash = hash_key(key)
        cached = await self.redis.get(self._cache_key(key_hash))
        if cached is not None:
            raw = cached.decode() if isinstance(cached, bytes) else cached
            if raw == _NEGATIVE:
                raise Unauthorized("Invalid API key.")
            info = KeyInfo.from_cache(json.loads(raw))
        else:
            found = await self.store.get_by_hash(key_hash)
            if found is None:
                # Short negative cache so a client hammering with a bad key doesn't hammer Postgres.
                await self.redis.set(self._cache_key(key_hash), _NEGATIVE, ex=10)
                raise Unauthorized("Invalid API key.")
            info = found
            await self.redis.set(self._cache_key(key_hash), json.dumps(info.to_cache()), ex=self.cache_ttl_s)
        if info.revoked:
            raise Unauthorized("API key has been revoked.")
        return info

    async def create_key(
        self, name: str, rpm: int | None = None, tpm: int | None = None, plaintext: str | None = None
    ) -> tuple[str, KeyInfo]:
        key = plaintext or generate_key()
        info = KeyInfo(id=uuid.uuid4(), name=name, prefix=key[:10], requests_per_minute=rpm, tokens_per_minute=tpm)
        await self.store.create(hash_key(key), info)
        await self.redis.delete(self._cache_key(hash_key(key)))  # clear any negative cache entry
        return key, info

    async def ensure_key(self, plaintext: str, name: str = "bootstrap") -> None:
        if await self.store.get_by_hash(hash_key(plaintext)) is None:
            await self.create_key(name, plaintext=plaintext)

    async def revoke(self, key_id: uuid.UUID) -> bool:
        key_hash = await self.store.revoke(key_id)
        if key_hash is None:
            return False
        # Revocation takes effect on every replica at once because the cache is shared.
        await self.redis.delete(self._cache_key(key_hash))
        return True
