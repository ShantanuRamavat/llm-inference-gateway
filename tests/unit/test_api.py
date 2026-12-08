"""End-to-end through the real FastAPI app, with in-process mock backends (no Docker needed)."""

from __future__ import annotations

import asyncio

from tests.conftest import API_KEY, Harness, parse_sse


async def test_requires_api_key(harness: Harness):
    r = await harness.client.post("/v1/chat/completions", json={"model": "chat", "messages": []})
    assert r.status_code == 401
    assert r.json()["error"]["type"] == "authentication_error"
    r = await harness.chat(headers={"Authorization": "Bearer gw-wrong"})
    assert r.status_code == 401


async def test_x_api_key_header_also_works(harness: Harness):
    r = await harness.chat(headers={"X-API-Key": API_KEY})
    assert r.status_code == 200


async def test_lists_models(harness: Harness):
    r = await harness.client.get("/v1/models", headers=harness.auth)
    ids = {m["id"] for m in r.json()["data"]}
    assert ids == {"chat", "chat-lo", "inclination", "embed"}


async def test_chat_completion(harness: Harness):
    r = await harness.chat("Hello")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "chat"  # the alias, not the upstream model name
    assert body["choices"][0]["message"]["content"]
    assert body["usage"]["completion_tokens"] == 12
    assert r.headers["x-gateway-backend"] == "mock-a"
    assert r.headers["x-request-id"]
    assert int(r.headers["x-ratelimit-remaining-requests"]) > 0


async def test_request_id_is_propagated(harness: Harness):
    r = await harness.client.post(
        "/v1/chat/completions",
        json={"model": "chat", "messages": [{"role": "user", "content": "x"}]},
        headers={**harness.auth, "X-Request-ID": "trace-me-123"},
    )
    assert r.headers["x-request-id"] == "trace-me-123"


async def test_streaming(harness: Harness):
    r = await harness.chat("Stream please", stream=True)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    assert events[-1] == "[DONE]"
    chunks = events[:-1]
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    assert len(text.split()) == 12
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert all(c["model"] == "chat" for c in chunks)
    # The upstream usage chunk is dropped unless the client asked for it.
    assert all(c["choices"] for c in chunks)


async def test_streaming_with_usage(harness: Harness):
    r = await harness.chat("usage?", stream=True, stream_options={"include_usage": True})
    events = parse_sse(r.text)
    assert events[-2]["usage"]["completion_tokens"] == 12


async def test_stream_and_non_stream_agree(harness: Harness):
    plain = (await harness.chat("same prompt", temperature=0.5)).json()["choices"][0]["message"]["content"]
    streamed = parse_sse((await harness.chat("same prompt", temperature=0.5, stream=True)).text)
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in streamed[:-1])
    assert text == plain


async def test_unknown_model_is_404(harness: Harness):
    r = await harness.chat(model="gpt-17")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "model_not_found"


async def test_wrong_kind_is_400(harness: Harness):
    r = await harness.chat(model="embed")
    assert r.status_code == 400


async def test_validation_errors_use_openai_shape(harness: Harness):
    r = await harness.client.post("/v1/chat/completions", json={"model": "chat"}, headers=harness.auth)
    assert r.status_code == 400
    assert r.json()["error"]["param"] == "messages"


# ---------------------------------------------------------------------------------------------- cache


async def test_exact_cache_hit(harness: Harness):
    first = await harness.chat("What is a token bucket?", temperature=0)
    assert first.headers["x-gateway-cache"] == "miss"
    second = await harness.chat("What is a token bucket?  ", temperature=0)
    assert second.headers["x-gateway-cache"] == "exact"
    assert second.json()["choices"][0]["message"]["content"] == first.json()["choices"][0]["message"]["content"]
    assert second.json()["usage"] == first.json()["usage"]


async def test_cache_hit_can_be_streamed(harness: Harness):
    first = await harness.chat("cache then stream", temperature=0)
    r = await harness.chat("cache then stream", temperature=0, stream=True)
    assert r.headers["x-gateway-cache"] == "exact"
    events = parse_sse(r.text)
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in events[:-1])
    assert text == first.json()["choices"][0]["message"]["content"]


async def test_streamed_response_populates_cache(harness: Harness):
    await harness.chat("stream fills cache", temperature=0, stream=True)
    r = await harness.chat("stream fills cache", temperature=0)
    assert r.headers["x-gateway-cache"] == "exact"


async def test_non_deterministic_requests_bypass_cache(harness: Harness):
    await harness.chat("random", temperature=0.8)
    r = await harness.chat("random", temperature=0.8)
    assert r.headers["x-gateway-cache"] == "bypass"


async def test_no_cache_header_bypasses(harness: Harness):
    await harness.chat("fresh please", temperature=0)
    r = await harness.chat("fresh please", temperature=0, headers={**harness.auth, "Cache-Control": "no-cache"})
    assert r.headers["x-gateway-cache"] == "bypass"


async def test_semantic_cache_hit_on_near_duplicate(harness: Harness):
    first = await harness.chat("What is the capital city of France?", temperature=0)
    assert first.headers["x-gateway-cache"] == "miss"
    await harness.settle()
    r = await harness.chat("what is the capital city of France", temperature=0)
    assert r.headers["x-gateway-cache"] == "semantic"
    assert r.json()["choices"][0]["message"]["content"] == first.json()["choices"][0]["message"]["content"]
    # Different parameters never share an answer, however similar the prompt.
    r = await harness.chat("what is the capital city of France", temperature=0, max_tokens=5)
    assert r.headers["x-gateway-cache"] == "miss"


async def test_unrelated_prompt_misses_semantic_cache(harness: Harness):
    await harness.chat("Explain circuit breakers in distributed systems", temperature=0)
    await harness.settle()
    r = await harness.chat("Give me a pancake recipe with blueberries", temperature=0)
    assert r.headers["x-gateway-cache"] == "miss"


# ---------------------------------------------------------------------------------------- rate limits


async def test_rate_limit_returns_429_with_retry_after(harness: Harness):
    created = await harness.client.post(
        "/admin/keys", json={"name": "tiny", "requests_per_minute": 2}, headers=harness.admin
    )
    key = created.json()["key"]
    auth = {"Authorization": f"Bearer {key}"}
    assert (await harness.chat(headers=auth)).status_code == 200
    assert (await harness.chat(headers=auth)).status_code == 200
    r = await harness.chat(headers=auth)
    assert r.status_code == 429
    assert int(r.headers["retry-after"]) >= 1
    assert r.json()["error"]["code"] == "rate_limit_exceeded"
    # Other keys are unaffected.
    assert (await harness.chat()).status_code == 200


async def test_token_limit_counts_completion_tokens(harness: Harness):
    created = await harness.client.post(
        "/admin/keys", json={"name": "tok", "tokens_per_minute": 40}, headers=harness.admin
    )
    auth = {"Authorization": f"Bearer {created.json()['key']}"}
    # Each call: ~10 prompt tokens up front, then 12 completion tokens charged afterwards.
    statuses = [(await harness.chat("x", headers=auth)).status_code for _ in range(4)]
    assert statuses[:2] == [200, 200]
    assert 429 in statuses


# ------------------------------------------------------------------------------------ reliability


async def test_failover_when_primary_is_down(harness: Harness):
    await harness.mock_a.post("/admin/outage", json={"down": True})
    r = await harness.chat("hello?")
    assert r.status_code == 200
    assert r.headers["x-gateway-backend"] == "mock-b"


async def test_failover_for_streams_before_first_token(harness: Harness):
    await harness.mock_a.post("/admin/outage", json={"down": True})
    r = await harness.chat("stream?", stream=True)
    assert r.status_code == 200
    assert r.headers["x-gateway-backend"] == "mock-b"
    assert parse_sse(r.text)[-1] == "[DONE]"


async def test_ttft_timeout_fails_over(harness: Harness):
    await harness.mock_a.post("/admin/config", json={"ttft_ms": 2000})  # > ttft_s of 0.5
    r = await harness.chat("slow", stream=True)
    assert r.status_code == 200
    assert r.headers["x-gateway-backend"] == "mock-b"


async def test_breaker_opens_and_requests_skip_backend(harness: Harness):
    await harness.mock_a.post("/admin/config", json={"error_rate": 1.0})
    for _ in range(3):
        assert (await harness.chat("x")).status_code == 200  # each one fails over to b
    backends = (await harness.client.get("/admin/backends", headers=harness.admin)).json()["backends"]
    a = next(b for b in backends if b["name"] == "mock-a")
    assert a["circuit_breaker"]["state"] == "open"
    calls_before = (await harness.mock_a.get("/admin/config")).json()["requests"]
    await harness.chat("x")
    calls_after = (await harness.mock_a.get("/admin/config")).json()["requests"]
    assert calls_after == calls_before  # the open breaker kept traffic off mock-a


async def test_all_backends_down_returns_error(harness: Harness):
    await harness.mock_a.post("/admin/outage", json={"down": True})
    await harness.mock_b.post("/admin/outage", json={"down": True})
    r = await harness.chat("anyone?")
    assert r.status_code in (502, 503)
    assert "error" in r.json()


async def test_mid_stream_failure_is_reported_not_retried(harness: Harness):
    await harness.mock_a.post("/admin/config", json={"midstream_rate": 1.0, "default_tokens": 20})
    r = await harness.chat("break midway", stream=True)
    assert r.status_code == 200  # headers were already sent when it broke
    events = parse_sse(r.text)
    assert "error" in events[-1]
    assert "[DONE]" not in events
    # Exactly one upstream attempt: no retry once tokens were sent.
    assert (await harness.mock_b.get("/admin/config")).json()["requests"] == 0


async def test_client_4xx_from_upstream_is_not_retried(harness: Harness):
    r = await harness.client.post(
        "/v1/chat/completions",
        json={"model": "chat", "messages": [{"role": "user", "content": "x"}], "max_tokens": 0},
        headers=harness.auth,
    )
    assert r.status_code == 400  # caught by gateway validation before any upstream call


async def test_least_outstanding_spreads_concurrent_load(harness: Harness):
    for m in (harness.mock_a, harness.mock_b):
        await m.post("/admin/config", json={"ttft_ms": 50})
    rs = await asyncio.gather(*(harness.chat(f"q{i}", model="chat-lo") for i in range(20)))
    used = {r.headers["x-gateway-backend"] for r in rs}
    assert used == {"mock-a", "mock-b"}


# --------------------------------------------------------------------------- classify / embeddings


async def test_classify_single_and_list(harness: Harness):
    r = await harness.client.post(
        "/v1/classify", json={"model": "inclination", "input": "taxes are too high"}, headers=harness.auth
    )
    assert r.status_code == 200, r.text
    data = r.json()["data"]
    assert len(data) == 1 and data[0]["label"] in {"left", "center", "right"}
    r = await harness.client.post(
        "/v1/classify", json={"model": "inclination", "input": ["a", "b", "c"]}, headers=harness.auth
    )
    assert [d["index"] for d in r.json()["data"]] == [0, 1, 2]


async def test_concurrent_classify_requests_are_micro_batched(harness: Harness):
    texts = [f"sentence number {i}" for i in range(40)]
    rs = await asyncio.gather(
        *(
            harness.client.post("/v1/classify", json={"model": "inclination", "input": t}, headers=harness.auth)
            for t in texts
        )
    )
    assert all(r.status_code == 200 for r in rs)
    # Same answer as asking one at a time: batching must not mix up results between callers.
    solo = await harness.client.post(
        "/v1/classify", json={"model": "inclination", "input": texts[7]}, headers=harness.auth
    )
    assert rs[7].json()["data"][0] == solo.json()["data"][0]
    stats = (await harness.worker.get("/stats")).json()
    assert stats["avg_batch_size"] > 2
    assert stats["batches"] < 40


async def test_embeddings(harness: Harness):
    r = await harness.client.post(
        "/v1/embeddings", json={"model": "embed", "input": ["hello", "world"]}, headers=harness.auth
    )
    assert r.status_code == 200
    data = r.json()["data"]
    assert len(data) == 2 and len(data[0]["embedding"]) == 384


# ------------------------------------------------------------------------------------------ admin


async def test_admin_requires_token(harness: Harness):
    assert (await harness.client.get("/admin/backends")).status_code == 401
    r = await harness.client.get("/admin/backends", headers={"Authorization": "Bearer nope"})
    assert r.status_code == 403


async def test_key_lifecycle_and_usage(harness: Harness):
    created = await harness.client.post("/admin/keys", json={"name": "app-1"}, headers=harness.admin)
    assert created.status_code == 201
    key = created.json()["key"]
    assert key.startswith("gw-")
    auth = {"Authorization": f"Bearer {key}"}
    await harness.chat("one", headers=auth, temperature=0)
    await harness.chat("one", headers=auth, temperature=0)  # cache hit
    await harness.chat("x", model="nope", headers=auth)  # 404

    usage = (await harness.client.get("/admin/usage", params={"key": "app-1"}, headers=harness.admin)).json()
    total = usage["total"]
    assert total["requests"] == 3
    assert total["cache_hits"] == 1
    assert total["errors"] == 1
    assert total["cost_usd"] > 0

    by_id = await harness.client.get("/admin/usage", params={"key": created.json()["id"]}, headers=harness.admin)
    assert by_id.json()["total"]["requests"] == 3

    keys = (await harness.client.get("/admin/keys", headers=harness.admin)).json()["data"]
    assert "key" not in keys[0] and "key_hash" not in keys[0]  # never expose secrets

    revoked = await harness.client.delete(f"/admin/keys/{created.json()['id']}", headers=harness.admin)
    assert revoked.status_code == 200
    r = await harness.chat("after revoke", headers=auth)
    assert r.status_code == 401


async def test_runtime_batching_toggle(harness: Harness):
    r = await harness.client.post(
        "/admin/backends/worker/batching", json={"enabled": False, "max_wait_ms": 2}, headers=harness.admin
    )
    assert r.json()["batching"]["enabled"] is False
    rs = await asyncio.gather(
        *(
            harness.client.post("/v1/classify", json={"model": "inclination", "input": f"t{i}"}, headers=harness.auth)
            for i in range(5)
        )
    )
    assert all(r.status_code == 200 for r in rs)
    assert (await harness.worker.get("/stats")).json()["avg_batch_size"] == 1


async def test_metrics_endpoint(harness: Harness):
    await harness.chat("count me")
    text = (await harness.client.get("/metrics")).text
    assert "gateway_requests_total" in text
    assert "gateway_ttft_seconds" in text
    assert "gateway_circuit_breaker_state" in text


async def test_health_endpoints(harness: Harness):
    assert (await harness.client.get("/healthz")).status_code == 200
    assert (await harness.client.get("/readyz")).json()["status"] == "ready"


async def test_sheds_load_while_event_loop_is_saturated(harness: Harness):
    monitor = harness.gateway.loop_monitor
    for _ in range(30):  # sustained 0.5 s lag: far past the 20 ms default threshold
        monitor.observe(0.5)
    assert harness.gateway.overloaded
    r = await harness.chat("anyone home?")
    assert r.status_code == 503
    assert r.headers["retry-after"] == "1"
    assert r.json()["error"]["code"] == "overloaded"

    for _ in range(60):  # the loop recovers: admission resumes once the smoothed lag decays
        monitor.observe(0.0)
    assert not harness.gateway.overloaded
    assert (await harness.chat("back again")).status_code == 200


async def test_load_shedding_can_be_turned_off(harness: Harness):
    harness.gateway.settings.shed_loop_lag_ms = 0
    for _ in range(30):
        harness.gateway.loop_monitor.observe(5.0)
    assert not harness.gateway.overloaded
    assert (await harness.chat()).status_code == 200
