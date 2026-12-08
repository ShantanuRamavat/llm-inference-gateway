"""Mock OpenAI-compatible LLM for load and chaos tests, so none of them need a GPU or an API bill.

Knobs (env vars at start, or live via POST /admin/config):
  MOCK_TTFT_MS          delay before the first token           (default 150)
  MOCK_TOKEN_MS         delay between tokens                   (default 15)
  MOCK_JITTER           +/- fraction applied to both delays    (default 0.2)
  MOCK_ERROR_RATE       share of requests failing with HTTP 500 (default 0)
  MOCK_HANG_RATE        share of requests that never send a token (TTFT-timeout tests)
  MOCK_MIDSTREAM_RATE   share of streams that die after a few tokens
  MOCK_DEFAULT_TOKENS   completion length when max_tokens is not set (default 48)
  MOCK_NAME             name reported in responses (handy to see which replica answered)
Outages: POST /admin/outage {"seconds": 30} (or {"down": true} / {"down": false}) makes every endpoint,
health included, return 503.

Embeddings are hashed character trigrams, L2-normalised: no model, yet near-duplicate texts get
high cosine similarity, which is enough to exercise the semantic cache end to end.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import random
import re
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

WORDS = (
    "the gateway routes each request to a healthy backend while the cache answers repeated prompts "
    "and the batcher groups small classifier calls so the model sees fewer larger batches latency "
    "stays low throughput goes up rate limits keep one noisy tenant from starving everyone else"
).split()

EMBED_DIM = 384


class Knobs(BaseModel):
    ttft_ms: float = float(os.environ.get("MOCK_TTFT_MS", 150))
    token_ms: float = float(os.environ.get("MOCK_TOKEN_MS", 15))
    jitter: float = float(os.environ.get("MOCK_JITTER", 0.2))
    error_rate: float = float(os.environ.get("MOCK_ERROR_RATE", 0))
    hang_rate: float = float(os.environ.get("MOCK_HANG_RATE", 0))
    midstream_rate: float = float(os.environ.get("MOCK_MIDSTREAM_RATE", 0))
    default_tokens: int = int(os.environ.get("MOCK_DEFAULT_TOKENS", 48))
    name: str = os.environ.get("MOCK_NAME", "mock")


class KnobUpdate(BaseModel):
    ttft_ms: float | None = None
    token_ms: float | None = None
    jitter: float | None = None
    error_rate: float | None = None
    hang_rate: float | None = None
    midstream_rate: float | None = None
    default_tokens: int | None = None


class Outage(BaseModel):
    seconds: float | None = None
    down: bool | None = None


def create_app() -> FastAPI:
    app = FastAPI(title="Mock LLM backend")
    knobs = Knobs()
    state: dict[str, Any] = {"down_until": 0.0, "requests": 0, "active": 0}

    def is_down() -> bool:
        return time.monotonic() < state["down_until"]

    def jittered(ms: float) -> float:
        if ms <= 0:
            return 0.0
        return max(0.0, ms * (1 + random.uniform(-knobs.jitter, knobs.jitter))) / 1000

    def unavailable() -> JSONResponse:
        return JSONResponse({"error": {"message": "mock outage", "type": "server_error"}}, status_code=503)

    def completion_tokens(body: dict[str, Any]) -> list[str]:
        n = body.get("max_completion_tokens") or body.get("max_tokens") or knobs.default_tokens
        prompt = json.dumps(body.get("messages", []), sort_keys=True)
        seed = int(hashlib.sha256(prompt.encode()).hexdigest()[:8], 16)
        rng = random.Random(seed)  # same prompt -> same answer, like a temperature-0 model
        return [(" " if i else "") + rng.choice(WORDS) for i in range(int(n))]

    def prompt_tokens(body: dict[str, Any]) -> int:
        text = "".join(str(m.get("content", "")) for m in body.get("messages", []))
        return max(1, len(text) // 4)

    @app.get("/health")
    @app.get("/v1/health")
    async def health() -> Any:
        return unavailable() if is_down() else {"status": "ok", "name": knobs.name}

    @app.get("/v1/models")
    async def models() -> Any:
        if is_down():
            return unavailable()
        return {
            "object": "list",
            "data": [
                {"id": "mock-llm", "object": "model", "owned_by": "mock"},
                {"id": "mock-embed", "object": "model", "owned_by": "mock"},
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> Any:
        body = await request.json()
        state["requests"] += 1
        if is_down():
            return unavailable()
        if random.random() < knobs.error_rate:
            return JSONResponse({"error": {"message": "injected failure", "type": "server_error"}}, status_code=500)
        tokens = completion_tokens(body)
        model = body.get("model", "mock-llm")
        p_tokens = prompt_tokens(body)
        cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        hang = random.random() < knobs.hang_rate

        if not body.get("stream"):
            state["active"] += 1
            try:
                if hang:
                    await asyncio.sleep(3600)
                await asyncio.sleep(jittered(knobs.ttft_ms) + sum(jittered(knobs.token_ms) for _ in tokens[1:]))
            finally:
                state["active"] -= 1
            return {
                "id": cid,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "system_fingerprint": knobs.name,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "".join(tokens)},
                        "finish_reason": "length" if body.get("max_tokens") else "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": p_tokens,
                    "completion_tokens": len(tokens),
                    "total_tokens": p_tokens + len(tokens),
                },
            }

        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        die_after = random.randint(1, max(1, len(tokens) // 2)) if random.random() < knobs.midstream_rate else None

        async def events() -> AsyncIterator[bytes]:
            state["active"] += 1
            try:

                def chunk(delta: dict[str, Any], finish: str | None = None) -> bytes:
                    payload = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": model,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                    }
                    return f"data: {json.dumps(payload)}\n\n".encode()

                if hang:
                    await asyncio.sleep(3600)
                await asyncio.sleep(jittered(knobs.ttft_ms))
                yield chunk({"role": "assistant", "content": ""})
                for i, tok in enumerate(tokens):
                    if i:
                        await asyncio.sleep(jittered(knobs.token_ms))
                    if die_after is not None and i == die_after:
                        raise RuntimeError("injected mid-stream failure")  # drops the connection
                    yield chunk({"content": tok})
                yield chunk({}, "length" if body.get("max_tokens") else "stop")
                if include_usage:
                    usage = {
                        "prompt_tokens": p_tokens,
                        "completion_tokens": len(tokens),
                        "total_tokens": p_tokens + len(tokens),
                    }
                    final = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "model": model,
                        "choices": [],
                        "usage": usage,
                    }
                    yield f"data: {json.dumps(final)}\n\n".encode()
                yield b"data: [DONE]\n\n"
            finally:
                state["active"] -= 1

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.post("/v1/embeddings")
    async def embeddings(request: Request) -> Any:
        if is_down():
            return unavailable()
        body = await request.json()
        inputs = body["input"] if isinstance(body["input"], list) else [body["input"]]
        await asyncio.sleep(jittered(5))
        return {
            "object": "list",
            "model": body.get("model", "mock-embed"),
            "data": [
                {"object": "embedding", "index": i, "embedding": trigram_embedding(t)} for i, t in enumerate(inputs)
            ],
            "usage": {"prompt_tokens": sum(len(t) // 4 for t in inputs), "total_tokens": 0},
        }

    @app.get("/admin/config")
    async def get_config() -> Any:
        return {**knobs.model_dump(), "down": is_down(), **state}

    @app.post("/admin/config")
    async def set_config(update: KnobUpdate) -> Any:
        for k, v in update.model_dump(exclude_none=True).items():
            setattr(knobs, k, v)
        return knobs.model_dump()

    @app.post("/admin/outage")
    async def outage(body: Outage) -> Any:
        if body.down is False:
            state["down_until"] = 0.0
        elif body.down is True:
            state["down_until"] = float("inf")
        elif body.seconds is not None:
            state["down_until"] = time.monotonic() + body.seconds
        return {"down": is_down()}

    return app


def trigram_embedding(text: str, dim: int = EMBED_DIM) -> list[float]:
    """Feature-hashed character trigrams, L2-normalised (a poor man's sentence embedding)."""
    vec = [0.0] * dim
    # Case and punctuation are dropped so trivial variants ("What is X?" / "what is x") match, roughly
    # like a real sentence encoder would; word order and wording still matter.
    words = re.sub(r"[^a-z0-9]+", " ", text.lower()).split()
    t = f"  {' '.join(words)}  "
    for i in range(len(t) - 2):
        h = int.from_bytes(hashlib.blake2b(t[i : i + 3].encode(), digest_size=4).digest(), "little")
        vec[h % dim] += 1.0 if (h >> 31) & 1 else -1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


app = create_app()
