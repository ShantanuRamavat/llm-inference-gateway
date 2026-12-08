"""Adapter for the classifier/embedding worker (classifier/app.py). Its endpoints take lists, which
is what lets the gateway's micro-batcher send many callers' inputs in one model forward pass."""

from __future__ import annotations

from typing import Any

import httpx

from gateway.backends.base import Backend, raise_for_upstream, translate_httpx_error
from gateway.errors import UpstreamError


class ClassifierBackend(Backend):
    async def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        try:
            resp = await self.client.post(path, json=body)
        except httpx.HTTPError as exc:
            raise translate_httpx_error(exc, self.name) from exc
        raise_for_upstream(resp, self.name)
        result: dict[str, Any] = resp.json()
        return result

    async def classify(self, inputs: list[str], model: str) -> list[dict[str, Any]]:
        data = await self._post("/classify", {"model": model, "inputs": inputs})
        results: list[dict[str, Any]] = data["results"]
        if len(results) != len(inputs):
            raise UpstreamError(f"{self.name}: expected {len(inputs)} results, got {len(results)}", kind="protocol")
        return results

    async def embed(self, inputs: list[str], model: str) -> list[list[float]]:
        data = await self._post("/embed", {"model": model, "inputs": inputs})
        embeddings: list[list[float]] = data["embeddings"]
        if len(embeddings) != len(inputs):
            raise UpstreamError(f"{self.name}: expected {len(inputs)} embeddings", kind="protocol")
        return embeddings
