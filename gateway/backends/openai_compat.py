"""Adapter for any OpenAI-compatible server: vLLM, Groq, OpenAI, and the mock backend."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from gateway.backends.base import Backend, ChatResult, StreamEvent, raise_for_upstream, translate_httpx_error
from gateway.errors import UpstreamError
from gateway.schemas import ChatCompletionRequest


class OpenAICompatBackend(Backend):
    async def chat(self, req: ChatCompletionRequest, model: str) -> ChatResult:
        try:
            resp = await self.client.post("/chat/completions", json=req.upstream_payload(model, stream=False))
        except httpx.HTTPError as exc:
            raise translate_httpx_error(exc, self.name) from exc
        raise_for_upstream(resp, self.name)
        body = resp.json()
        try:
            choice = body["choices"][0]
            usage = body.get("usage") or {}
            return ChatResult(
                content=choice["message"].get("content") or "",
                finish_reason=choice.get("finish_reason") or "stop",
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                raw=body,
            )
        except (KeyError, IndexError, TypeError) as exc:
            raise UpstreamError(f"{self.name}: malformed response", kind="protocol") from exc

    async def stream_chat(self, req: ChatCompletionRequest, model: str) -> AsyncIterator[StreamEvent]:
        payload = req.upstream_payload(model, stream=True)
        try:
            # The `async with` matters: if the client disconnects, the task running this generator is
            # cancelled, the context exits, and httpx closes the upstream connection. vLLM notices the
            # closed socket and aborts the sequence, freeing its KV-cache blocks.
            async with self.client.stream("POST", "/chat/completions", json=payload) as resp:
                if resp.status_code >= 400:
                    raise_for_upstream(resp, self.name, await resp.aread())
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue  # SSE comments / keep-alives / event names
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return
                    yield _parse_chunk(data, self.name)
                # EOF without the [DONE] sentinel: the server died or the connection was cut cleanly.
                raise UpstreamError(f"{self.name}: stream ended without [DONE]", kind="protocol")
        except httpx.HTTPError as exc:
            raise translate_httpx_error(exc, self.name) from exc

    async def embed(self, inputs: list[str], model: str) -> list[list[float]]:
        try:
            resp = await self.client.post("/embeddings", json={"model": model, "input": inputs})
        except httpx.HTTPError as exc:
            raise translate_httpx_error(exc, self.name) from exc
        raise_for_upstream(resp, self.name)
        data = sorted(resp.json()["data"], key=lambda d: d["index"])
        return [d["embedding"] for d in data]


def _parse_chunk(data: str, backend: str) -> StreamEvent:
    try:
        chunk: dict[str, Any] = json.loads(data)
    except json.JSONDecodeError as exc:
        raise UpstreamError(f"{backend}: bad SSE payload", kind="protocol") from exc
    if "error" in chunk:
        raise UpstreamError(f"{backend}: stream error: {chunk['error']}", kind="http_5xx")
    text, finish = "", None
    choices = chunk.get("choices") or []
    if choices:
        delta = choices[0].get("delta") or {}
        text = delta.get("content") or ""
        finish = choices[0].get("finish_reason")
    return StreamEvent(chunk=chunk, text=text, finish_reason=finish, usage=chunk.get("usage"))
