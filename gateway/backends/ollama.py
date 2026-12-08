"""Adapter for Ollama's native API (/api/chat with NDJSON streaming), translated to OpenAI shapes."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from gateway.backends.base import Backend, ChatResult, StreamEvent, raise_for_upstream, translate_httpx_error
from gateway.errors import UpstreamError
from gateway.schemas import ChatCompletionRequest, chat_chunk, new_completion_id


def _options(req: ChatCompletionRequest) -> dict[str, Any]:
    opts: dict[str, Any] = {}
    if req.temperature is not None:
        opts["temperature"] = req.temperature
    if req.top_p is not None:
        opts["top_p"] = req.top_p
    if req.seed is not None:
        opts["seed"] = req.seed
    if req.completion_budget is not None:
        opts["num_predict"] = req.completion_budget
    if req.stop is not None:
        opts["stop"] = [req.stop] if isinstance(req.stop, str) else req.stop
    if req.presence_penalty is not None:
        opts["presence_penalty"] = req.presence_penalty
    if req.frequency_penalty is not None:
        opts["frequency_penalty"] = req.frequency_penalty
    return opts


def _messages(req: ChatCompletionRequest) -> list[dict[str, Any]]:
    out = []
    for m in req.messages:
        content = m.content
        if isinstance(content, list):  # Ollama wants plain text; keep the text parts
            content = "".join(p.get("text", "") for p in content if p.get("type") == "text")
        out.append({"role": m.role, "content": content or ""})
    return out


def _finish(done_reason: str | None) -> str:
    return "length" if done_reason == "length" else "stop"


class OllamaBackend(Backend):
    async def chat(self, req: ChatCompletionRequest, model: str) -> ChatResult:
        body = {"model": model, "messages": _messages(req), "stream": False, "options": _options(req)}
        try:
            resp = await self.client.post("/api/chat", json=body)
        except httpx.HTTPError as exc:
            raise translate_httpx_error(exc, self.name) from exc
        raise_for_upstream(resp, self.name)
        data = resp.json()
        return ChatResult(
            content=(data.get("message") or {}).get("content", ""),
            finish_reason=_finish(data.get("done_reason")),
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
        )

    async def stream_chat(self, req: ChatCompletionRequest, model: str) -> AsyncIterator[StreamEvent]:
        body = {"model": model, "messages": _messages(req), "stream": True, "options": _options(req)}
        cid = new_completion_id()
        first = True
        try:
            async with self.client.stream("POST", "/api/chat", json=body) as resp:
                if resp.status_code >= 400:
                    raise_for_upstream(resp, self.name, await resp.aread())
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise UpstreamError(f"{self.name}: bad NDJSON line", kind="protocol") from exc
                    if "error" in data:
                        raise UpstreamError(f"{self.name}: {data['error']}", kind="http_5xx")
                    text = (data.get("message") or {}).get("content", "")
                    if data.get("done"):
                        finish = _finish(data.get("done_reason"))
                        usage = {
                            "prompt_tokens": data.get("prompt_eval_count", 0),
                            "completion_tokens": data.get("eval_count", 0),
                        }
                        yield StreamEvent(
                            chunk=chat_chunk(
                                completion_id=cid, model=model, content=text or None, finish_reason=finish
                            ),
                            text=text,
                            finish_reason=finish,
                            usage=usage,
                        )
                        return
                    yield StreamEvent(
                        chunk=chat_chunk(
                            completion_id=cid, model=model, content=text, role="assistant" if first else None
                        ),
                        text=text,
                    )
                    first = False
        except httpx.HTTPError as exc:
            raise translate_httpx_error(exc, self.name) from exc

    async def embed(self, inputs: list[str], model: str) -> list[list[float]]:
        try:
            resp = await self.client.post("/api/embed", json={"model": model, "input": inputs})
        except httpx.HTTPError as exc:
            raise translate_httpx_error(exc, self.name) from exc
        raise_for_upstream(resp, self.name)
        return list(resp.json()["embeddings"])
