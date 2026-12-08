"""Two-level response cache: exact (Redis, SHA-256 key) then semantic (Qdrant, cosine similarity)."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from typing import Any

from redis.asyncio import Redis

from gateway.cache import keys
from gateway.config import CacheConfig
from gateway.schemas import ChatCompletionRequest
from gateway.telemetry import metrics
from gateway.telemetry.logging import get_logger
from gateway.telemetry.tracing import tracer

log = get_logger(__name__)

Embedder = Callable[[str], Awaitable[list[float]]]


@dataclass(slots=True)
class CachedCompletion:
    content: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    backend: str | None
    cost_usd: float  # what this answer cost upstream, so a hit can report dollars saved

    def dumps(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def loads(cls, raw: str | bytes) -> CachedCompletion:
        return cls(**json.loads(raw))


@dataclass(slots=True)
class CacheLookup:
    hit: CacheHit | None
    vector: list[float] | None = None  # the prompt embedding, if the semantic layer computed one


@dataclass(slots=True)
class CacheHit:
    layer: str  # "exact" | "semantic"
    entry: CachedCompletion
    similarity: float | None = None


class SemanticCache:
    """Nearest-neighbour lookup in Qdrant, restricted to entries with the same model and parameters."""

    def __init__(self, client: Any, embed: Embedder, cfg: CacheConfig) -> None:
        self.client = client
        self.embed = embed
        self.cfg = cfg
        self.collection = cfg.semantic_collection
        self._ready = False

    async def ensure_collection(self) -> None:
        from qdrant_client import models as qm

        dim = len(await self.embed("dimension probe"))
        if not await self.client.collection_exists(self.collection):
            await self.client.create_collection(
                self.collection, vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE)
            )
            await self.client.create_payload_index(self.collection, "params", qm.PayloadSchemaType.KEYWORD)
            await self.client.create_payload_index(self.collection, "created_at", qm.PayloadSchemaType.FLOAT)
        self._ready = True

    async def lookup(
        self, req: ChatCompletionRequest
    ) -> tuple[tuple[CachedCompletion, float] | None, list[float] | None]:
        """Returns (match or None, the prompt's embedding). The embedding is handed back so that
        storing the response after a miss doesn't have to compute it a second time."""
        from qdrant_client import models as qm

        if not self._ready:
            return None, None
        vector = await self.embed(keys.semantic_text(req))
        # Qdrant has no per-point TTL, so expiry is a filter on the write time (plus a cleanup job).
        flt = qm.Filter(
            must=[
                qm.FieldCondition(key="params", match=qm.MatchValue(value=keys.params_fingerprint(req))),
                qm.FieldCondition(key="created_at", range=qm.Range(gte=time.time() - self.cfg.semantic_ttl_s)),
            ]
        )
        result = await self.client.query_points(
            self.collection,
            query=vector,
            query_filter=flt,
            limit=1,
            score_threshold=self.cfg.semantic_threshold,
            with_payload=True,
        )
        if not result.points:
            return None, vector
        point = result.points[0]
        return (CachedCompletion.loads(point.payload["entry"]), float(point.score)), vector

    async def store(
        self, req: ChatCompletionRequest, entry: CachedCompletion, vector: list[float] | None = None
    ) -> None:
        from qdrant_client import models as qm

        if not self._ready:
            return
        if vector is None:
            vector = await self.embed(keys.semantic_text(req))
        # Deterministic point id: the same exact request overwrites its own point instead of piling up.
        point_id = str(uuid.uuid5(uuid.NAMESPACE_OID, keys.exact_key(req)))
        await self.client.upsert(
            self.collection,
            wait=False,  # acknowledged once queued; no need to wait for Qdrant's WAL fsync
            points=[
                qm.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={
                        "params": keys.params_fingerprint(req),
                        "created_at": time.time(),
                        "entry": entry.dumps(),
                    },
                )
            ],
        )

    async def purge_expired(self) -> None:
        from qdrant_client import models as qm

        if not self._ready:
            return
        cutoff = time.time() - self.cfg.semantic_ttl_s
        await self.client.delete(
            self.collection,
            points_selector=qm.FilterSelector(
                filter=qm.Filter(must=[qm.FieldCondition(key="created_at", range=qm.Range(lt=cutoff))])
            ),
        )


class ResponseCache:
    def __init__(self, redis: Redis, cfg: CacheConfig, semantic: SemanticCache | None = None) -> None:
        self.redis = redis
        self.cfg = cfg
        self.semantic = semantic if cfg.semantic_enabled else None

    async def lookup(self, req: ChatCompletionRequest) -> CacheLookup:
        with tracer.start_as_current_span("cache.exact"):
            raw = await self.redis.get(keys.exact_key(req))
        if raw is not None:
            metrics.CACHE_LOOKUPS.labels(layer="exact", result="hit").inc()
            return CacheLookup(CacheHit("exact", CachedCompletion.loads(raw)))
        metrics.CACHE_LOOKUPS.labels(layer="exact", result="miss").inc()

        if self.semantic is None:
            return CacheLookup(None)
        with tracer.start_as_current_span("cache.semantic") as span:
            try:
                found, vector = await self.semantic.lookup(req)
            except Exception as exc:  # the cache must never take the request down with it
                log.warning("semantic_cache_lookup_failed", error=f"{type(exc).__name__}: {exc}")
                metrics.CACHE_LOOKUPS.labels(layer="semantic", result="error").inc()
                return CacheLookup(None)
            if found is None:
                metrics.CACHE_LOOKUPS.labels(layer="semantic", result="miss").inc()
                return CacheLookup(None, vector)
            entry, score = found
            span.set_attribute("cache.similarity", score)
        metrics.CACHE_LOOKUPS.labels(layer="semantic", result="hit").inc()
        # Promote to the exact layer so the next identical request skips the embedding call.
        await self.redis.set(keys.exact_key(req), entry.dumps(), ex=self.cfg.exact_ttl_s)
        return CacheLookup(CacheHit("semantic", entry, similarity=score), vector)

    async def store_exact(self, req: ChatCompletionRequest, entry: CachedCompletion) -> None:
        await self.redis.set(keys.exact_key(req), entry.dumps(), ex=self.cfg.exact_ttl_s)

    async def store_semantic(
        self, req: ChatCompletionRequest, entry: CachedCompletion, vector: list[float] | None
    ) -> None:
        if self.semantic is None:
            return
        try:
            await self.semantic.store(req, entry, vector)
        except Exception as exc:
            log.warning("semantic_cache_store_failed", error=f"{type(exc).__name__}: {exc}")

    async def store(self, req: ChatCompletionRequest, entry: CachedCompletion) -> None:
        await self.store_exact(req, entry)
        await self.store_semantic(req, entry, None)
