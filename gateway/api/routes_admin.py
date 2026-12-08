"""Admin endpoints: API keys, usage, backend health/breakers, and runtime batching knobs."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from gateway.api.deps import get_gateway, require_admin
from gateway.core import Gateway
from gateway.errors import BadRequest, NotFound
from gateway.schemas import CreateKeyRequest

router = APIRouter(prefix="/admin", dependencies=[Depends(require_admin)])


@router.post("/keys", status_code=201)
async def create_key(body: CreateKeyRequest, gw: Gateway = Depends(get_gateway)) -> JSONResponse:
    key, info = await gw.auth.create_key(body.name, body.requests_per_minute, body.tokens_per_minute)
    # The plaintext key appears in this response only; the database keeps its hash.
    return JSONResponse({**info.public(), "key": key}, status_code=201)


@router.get("/keys")
async def list_keys(gw: Gateway = Depends(get_gateway)) -> dict[str, Any]:
    return {"data": [k.public() for k in await gw.auth.store.list()]}


@router.delete("/keys/{key_id}")
async def revoke_key(key_id: uuid.UUID, gw: Gateway = Depends(get_gateway)) -> dict[str, Any]:
    if not await gw.auth.revoke(key_id):
        raise NotFound("No such key.", code="key_not_found")
    return {"id": str(key_id), "revoked": True}


@router.get("/usage")
async def usage(
    key: str = Query(description="Key id (UUID) or key name"),
    since: datetime | None = Query(default=None, description="ISO-8601 lower bound, e.g. 2026-12-01T00:00:00Z"),
    gw: Gateway = Depends(get_gateway),
) -> dict[str, Any]:
    store = gw.auth.store
    try:
        info = await store.get(uuid.UUID(key))
        matches = [info] if info else []
    except ValueError:
        matches = await store.find_by_name(key)
    if not matches:
        raise NotFound(f"No key with id or name '{key}'.", code="key_not_found")
    if len(matches) > 1:
        raise BadRequest(f"Several keys are named '{key}'; pass the key id instead.")
    await gw.usage.flush()  # include rows still waiting in this replica's write queue
    summary = await gw.usage_store.summary(matches[0].id, since)
    return {"key": matches[0].public(), "since": since.isoformat() if since else None, **summary}


@router.get("/backends")
async def backends(gw: Gateway = Depends(get_gateway)) -> dict[str, Any]:
    return {
        "draining": gw.draining,
        "inflight_requests": gw.inflight,
        "backends": gw.backends_view(),
        "batchers": {name: b.snapshot() for name, b in gw.batchers.items()},
    }


class BatchingUpdate(BaseModel):
    enabled: bool | None = None
    max_batch_size: int | None = Field(default=None, ge=1, le=1024)
    max_wait_ms: float | None = Field(default=None, ge=0, le=1000)


@router.post("/backends/{name}/batching")
async def set_batching(name: str, body: BatchingUpdate, gw: Gateway = Depends(get_gateway)) -> dict[str, Any]:
    """Retune micro-batching on this replica without a restart (used by the batching benchmark sweep)."""
    state = gw.states.get(name)
    if state is None:
        raise NotFound(f"No backend named '{name}'.", code="backend_not_found")
    update = body.model_dump(exclude_none=True)
    state.cfg = state.cfg.model_copy(update={"batching": state.cfg.batching.model_copy(update=update)})
    for bname, batcher in gw.batchers.items():
        if bname.startswith(f"{name}:"):
            batcher.configure(**update)
    return {"backend": name, "batching": state.cfg.batching.model_dump()}
