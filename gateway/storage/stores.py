"""Key and usage stores. The SQL versions are used in production; the in-memory ones in tests/dev."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

from sqlalchemy import case, func, select, update
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine

from gateway.storage.models import ApiKey, Base, UsageRecord


@dataclass(frozen=True, slots=True)
class KeyInfo:
    id: uuid.UUID
    name: str
    prefix: str
    requests_per_minute: int | None
    tokens_per_minute: int | None
    revoked: bool = False
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_cache(self) -> dict[str, Any]:
        return {
            "id": str(self.id),
            "name": self.name,
            "prefix": self.prefix,
            "rpm": self.requests_per_minute,
            "tpm": self.tokens_per_minute,
            "revoked": self.revoked,
        }

    @classmethod
    def from_cache(cls, d: dict[str, Any]) -> KeyInfo:
        return cls(
            id=uuid.UUID(d["id"]),
            name=d["name"],
            prefix=d["prefix"],
            requests_per_minute=d["rpm"],
            tokens_per_minute=d["tpm"],
            revoked=d["revoked"],
        )

    def public(self) -> dict[str, Any]:
        return {
            "id": str(self.id),
            "name": self.name,
            "prefix": self.prefix,
            "requests_per_minute": self.requests_per_minute,
            "tokens_per_minute": self.tokens_per_minute,
            "revoked": self.revoked,
            "created_at": self.created_at.isoformat(),
        }


@dataclass(slots=True)
class UsageRow:
    key_id: uuid.UUID
    request_id: str
    route: str
    model: str
    backend: str | None
    status: int
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    ttft_ms: float | None
    cost_usd: float
    cache: str
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


class KeyStore(Protocol):
    async def create(self, key_hash: str, info: KeyInfo) -> None: ...
    async def get_by_hash(self, key_hash: str) -> KeyInfo | None: ...
    async def get(self, key_id: uuid.UUID) -> KeyInfo | None: ...
    async def find_by_name(self, name: str) -> list[KeyInfo]: ...
    async def list(self) -> list[KeyInfo]: ...
    async def revoke(self, key_id: uuid.UUID) -> str | None: ...  # returns the key hash


class UsageStore(Protocol):
    async def insert_many(self, rows: list[UsageRow]) -> None: ...
    async def summary(self, key_id: uuid.UUID, since: datetime | None) -> dict[str, Any]: ...


def _summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0, "cache_hits": 0, "errors": 0}
    for r in rows:
        for k in total:
            total[k] += r[k]
    total["cost_usd"] = round(total["cost_usd"], 6)
    return {"total": total, "by_model": rows}


# ------------------------------------------------------------------------------------------------
# SQL (PostgreSQL via asyncpg)
# ------------------------------------------------------------------------------------------------


class Database:
    def __init__(self, url: str) -> None:
        self.engine: AsyncEngine = create_async_engine(url, pool_size=10, max_overflow=20, pool_pre_ping=True)
        self.sessions = async_sessionmaker(self.engine, expire_on_commit=False)

    async def create_schema(self) -> None:
        # Small project: create_all on startup. A larger one would run Alembic migrations in a Job.
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def close(self) -> None:
        await self.engine.dispose()


def _key_info(row: ApiKey) -> KeyInfo:
    return KeyInfo(
        id=row.id,
        name=row.name,
        prefix=row.prefix,
        requests_per_minute=row.requests_per_minute,
        tokens_per_minute=row.tokens_per_minute,
        revoked=row.revoked,
        created_at=row.created_at,
    )


class SqlKeyStore:
    def __init__(self, db: Database) -> None:
        self.db = db

    async def create(self, key_hash: str, info: KeyInfo) -> None:
        async with self.db.sessions.begin() as s:
            s.add(
                ApiKey(
                    id=info.id,
                    name=info.name,
                    key_hash=key_hash,
                    prefix=info.prefix,
                    requests_per_minute=info.requests_per_minute,
                    tokens_per_minute=info.tokens_per_minute,
                    revoked=info.revoked,
                    created_at=info.created_at,
                )
            )

    async def get_by_hash(self, key_hash: str) -> KeyInfo | None:
        async with self.db.sessions() as s:
            row = await s.scalar(select(ApiKey).where(ApiKey.key_hash == key_hash))
            return _key_info(row) if row else None

    async def get(self, key_id: uuid.UUID) -> KeyInfo | None:
        async with self.db.sessions() as s:
            row = await s.get(ApiKey, key_id)
            return _key_info(row) if row else None

    async def find_by_name(self, name: str) -> list[KeyInfo]:
        async with self.db.sessions() as s:
            rows = await s.scalars(select(ApiKey).where(ApiKey.name == name))
            return [_key_info(r) for r in rows]

    async def list(self) -> list[KeyInfo]:
        async with self.db.sessions() as s:
            rows = await s.scalars(select(ApiKey).order_by(ApiKey.created_at))
            return [_key_info(r) for r in rows]

    async def revoke(self, key_id: uuid.UUID) -> str | None:
        async with self.db.sessions.begin() as s:
            key_hash = await s.scalar(
                update(ApiKey).where(ApiKey.id == key_id).values(revoked=True).returning(ApiKey.key_hash)
            )
            return key_hash


class SqlUsageStore:
    def __init__(self, db: Database) -> None:
        self.db = db

    async def insert_many(self, rows: list[UsageRow]) -> None:
        if not rows:
            return
        async with self.db.sessions.begin() as s:
            s.add_all([UsageRecord(**_row_dict(r)) for r in rows])

    async def summary(self, key_id: uuid.UUID, since: datetime | None) -> dict[str, Any]:
        stmt = (
            select(
                UsageRecord.model,
                func.count().label("requests"),
                func.coalesce(func.sum(UsageRecord.prompt_tokens), 0).label("prompt_tokens"),
                func.coalesce(func.sum(UsageRecord.completion_tokens), 0).label("completion_tokens"),
                func.coalesce(func.sum(UsageRecord.cost_usd), 0.0).label("cost_usd"),
                func.sum(case((UsageRecord.cache.in_(["exact", "semantic"]), 1), else_=0)).label("cache_hits"),
                func.sum(case((UsageRecord.status >= 400, 1), else_=0)).label("errors"),
                func.avg(UsageRecord.latency_ms).label("avg_latency_ms"),
            )
            .where(UsageRecord.key_id == key_id)
            .group_by(UsageRecord.model)
            .order_by(UsageRecord.model)
        )
        if since is not None:
            stmt = stmt.where(UsageRecord.created_at >= since)
        async with self.db.sessions() as s:
            result = await s.execute(stmt)
            rows = [
                {
                    "model": r.model,
                    "requests": int(r.requests),
                    "prompt_tokens": int(r.prompt_tokens),
                    "completion_tokens": int(r.completion_tokens),
                    "cost_usd": float(r.cost_usd),
                    "cache_hits": int(r.cache_hits or 0),
                    "errors": int(r.errors or 0),
                    "avg_latency_ms": round(float(r.avg_latency_ms or 0), 2),
                }
                for r in result
            ]
        return _summarise(rows)


def _row_dict(r: UsageRow) -> dict[str, Any]:
    return {k: getattr(r, k) for k in UsageRow.__slots__}


# ------------------------------------------------------------------------------------------------
# In-memory
# ------------------------------------------------------------------------------------------------


class MemoryKeyStore:
    def __init__(self) -> None:
        self.by_hash: dict[str, KeyInfo] = {}

    async def create(self, key_hash: str, info: KeyInfo) -> None:
        self.by_hash[key_hash] = info

    async def get_by_hash(self, key_hash: str) -> KeyInfo | None:
        return self.by_hash.get(key_hash)

    async def get(self, key_id: uuid.UUID) -> KeyInfo | None:
        return next((k for k in self.by_hash.values() if k.id == key_id), None)

    async def find_by_name(self, name: str) -> list[KeyInfo]:
        return [k for k in self.by_hash.values() if k.name == name]

    async def list(self) -> list[KeyInfo]:
        return list(self.by_hash.values())

    async def revoke(self, key_id: uuid.UUID) -> str | None:
        for h, k in self.by_hash.items():
            if k.id == key_id:
                self.by_hash[h] = KeyInfo(
                    id=k.id,
                    name=k.name,
                    prefix=k.prefix,
                    requests_per_minute=k.requests_per_minute,
                    tokens_per_minute=k.tokens_per_minute,
                    revoked=True,
                    created_at=k.created_at,
                )
                return h
        return None


class MemoryUsageStore:
    def __init__(self) -> None:
        self.rows: list[UsageRow] = []

    async def insert_many(self, rows: list[UsageRow]) -> None:
        self.rows.extend(rows)

    async def summary(self, key_id: uuid.UUID, since: datetime | None) -> dict[str, Any]:
        groups: dict[str, dict[str, Any]] = {}
        for r in self.rows:
            if r.key_id != key_id or (since and r.created_at < since):
                continue
            g = groups.setdefault(
                r.model,
                {
                    "model": r.model,
                    "requests": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cost_usd": 0.0,
                    "cache_hits": 0,
                    "errors": 0,
                    "_lat": 0.0,
                },
            )
            g["requests"] += 1
            g["prompt_tokens"] += r.prompt_tokens
            g["completion_tokens"] += r.completion_tokens
            g["cost_usd"] += r.cost_usd
            g["cache_hits"] += int(r.cache in ("exact", "semantic"))
            g["errors"] += int(r.status >= 400)
            g["_lat"] += r.latency_ms
        rows = []
        for g in sorted(groups.values(), key=lambda x: x["model"]):
            lat = g.pop("_lat")
            g["avg_latency_ms"] = round(lat / g["requests"], 2)
            rows.append(g)
        return _summarise(rows)
