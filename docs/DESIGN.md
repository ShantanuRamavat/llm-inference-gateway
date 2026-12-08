# Design

This document explains how the gateway works and why it is built this way. The README covers how to
run it; BENCHMARKS.md has the measurements.

## Goals and non-goals

**Goals.** One OpenAI-compatible endpoint in front of many model backends that (1) stops one tenant
from starving others, (2) avoids paying twice for the same answer, (3) survives a backend outage
without the app noticing, and (4) makes latency and cost visible. Apps change only their base URL.

**Non-goals.** Training, prompt management, guardrails/moderation, and multi-region replication.
Token counts come from the backends; the gateway does not run tokenizers.

## Request path

```mermaid
flowchart LR
    C[Client / OpenAI SDK] --> LB[Load balancer]
    LB --> G1[Gateway replica]
    LB --> G2[Gateway replica]
    subgraph G1 [Gateway replica]
      A[1 Auth] --> R[2 Rate limit] --> K[3 Cache] --> RT[4 Route] --> F[5 Batch or forward] --> M[6 Record]
    end
    A -.key lookup.-> PG[(PostgreSQL)]
    A -.key cache.-> RD[(Redis)]
    R -.Lua token bucket.-> RD
    K -.exact.-> RD
    K -.semantic.-> QD[(Qdrant)]
    M -.usage rows.-> PG
    M -.metrics.-> PR[Prometheus]
    M -.spans.-> JG[Jaeger]
    F --> B1[vLLM / Ollama]
    F --> B2[Groq / OpenAI]
    F --> B3[Classifier worker]
    F --> B4[Mock backend]
```

| Stage | Where | Notes |
|---|---|---|
| 1. Auth | `gateway/auth/service.py` | SHA-256 of the key → Redis (60 s TTL, 10 s negative cache) → PostgreSQL. |
| 2. Rate limit | `gateway/ratelimit/` | Two token buckets per key (requests/min, tokens/min) in one Lua script. |
| 3. Cache | `gateway/cache/` | Exact SHA-256 key in Redis, then nearest neighbour in Qdrant. |
| 4. Route | `gateway/routing/router.py` | Alias → ordered candidates; skips open breakers and unhealthy backends. |
| 5. Forward | `gateway/core.py` | Retries, failover, per-backend concurrency slots, SSE relay, micro-batching. |
| 6. Record | `gateway/core.py`, `telemetry/` | Prometheus metrics, OTel spans, usage row queued for a batched insert. |

Every stage that needs shared state uses Redis or PostgreSQL. A replica's memory holds only
caches of that state and per-replica protection (breakers, concurrency slots, batch queues), so
any replica can serve any request and replicas can be added or killed freely.

## Rate limiting

**Algorithm.** A token bucket per key and dimension: capacity = the per-minute limit, refilled
continuously at limit/60 000 per millisecond. Compared with a fixed window it has no burst at
window edges; compared with a sliding log it stores two numbers per bucket instead of one entry
per request.

**Atomicity.** `token_bucket.lua` reads both buckets, refills them, decides, and writes back in one
script. Redis runs scripts to completion without interleaving other commands, so two replicas
cannot both read "1 token left" and both admit. The time comes from `redis.call('TIME')`, so
clock skew between replicas does not matter. The integration test
`test_rate_limit_holds_across_replicas` drives three independent connection pools at one key
concurrently and checks the admitted count never exceeds the bucket.

**Both-or-nothing.** A request is admitted only if both buckets allow it, and only then are both
decremented: a request rejected for tokens does not burn a request credit.

**Tokens are not known up front.** The prompt is estimated (~4 chars/token) and charged before the
call. After the response, the difference between the real prompt tokens and the estimate, plus the
completion tokens, is charged with `mode=charge`, which may push the bucket negative (debt, floored
at −capacity). The key is then blocked until the debt refills. This is fairer than reserving
`max_tokens` up front, which would reject requests that would have used a fraction of it.

**Over-limit response.** HTTP 429 with `Retry-After` (seconds until enough tokens refill, from the
script) and `X-RateLimit-Remaining-*` headers, matching OpenAI's shape so SDK retry logic works.

**Failure mode.** If Redis is down, requests fail (503). Failing open would make the limiter a
suggestion exactly when the system is unhealthy. A production variant could fail open with a
local, per-replica fallback limit.

## Caching

**Exact layer.** Key = SHA-256 of `{alias, normalized messages, output-affecting parameters}`.
Normalization trims leading/trailing whitespace and normalizes line endings (inner whitespace is
kept: it matters for code), fills OpenAI defaults (`top_p=1`, `n=1`), folds `max_completion_tokens`
into `max_tokens`, and drops fields that don't affect output (`stream`, `user`, `stream_options`).
So a streamed and a non-streamed request share one entry, and a hit can be replayed as SSE.

**Semantic layer.** The conversation is embedded (through the gateway's own `embed-small` alias, so
the embedding calls are micro-batched too) and searched in Qdrant with two filters: the same
*parameter fingerprint* (alias + parameters, without messages) and an age filter (Qdrant has no
TTL; an hourly job deletes expired points). A hit needs cosine similarity ≥ 0.95. A semantic hit
is also written to the exact layer, so the next identical request skips the embedding call.

**What is cacheable.** Only `temperature == 0`, `n == 1`, no `tools`/`functions`/`logprobs`, and no
`Cache-Control: no-cache|no-store`. An unset temperature is *not* cacheable: OpenAI's default is 1.

**Threshold trade-off.** 0.95 is conservative. Two prompts that differ in a negation ("is X safe" vs
"is X not safe") can embed above 0.9, so a lower threshold buys hit rate at the cost of wrong
answers. Scope it per alias (the fingerprint already prevents cross-model hits) and measure on real
traffic before lowering it. Even 0.95 is not safe everywhere: MiniLM scores "How does A affect B?"
against "How does B affect A?" at 0.997, and prompts that differ only in a number at 0.93-0.99
(measured in [BENCHMARKS.md](BENCHMARKS.md#3-cache-heavy-traffic)). Short prompts whose meaning
lives in word order or numbers need the semantic layer off for that alias, or a reranker on top.

**Dollars saved.** Each entry stores what it cost to generate; each hit adds that to
`gateway_cache_saved_usd_total`.

## Micro-batching

`gateway/batching/batcher.py`. Callers put an item on an `asyncio.Queue` and await a `Future`.
The loop takes the first item, then keeps taking items until `max_batch_size` is reached or
`max_wait_ms` has passed since **the first item arrived**, then calls the model once and resolves
each caller's future with its own result.

Design points:

* **The deadline belongs to the first item.** Measuring from the batch start instead would let a
  steady trickle hold the first caller indefinitely.
* **The batch slot is taken before the batch is formed.** With `max_concurrent_batches` slots all
  busy, new items wait in the queue, so the next batch comes out full. Under load the batcher grows
  batches by itself even with `max_wait_ms = 0`; under light load it adds at most `max_wait_ms`.
* **Cancelled callers are skipped.** A client that disconnects cancels its future; the item is
  dropped at dispatch time instead of wasting a slot in the batch.
* **One breaker verdict and one concurrency slot per batch.** Otherwise one failed batch of 32 would
  count as 32 failures and trip the breaker on its own.
* **Bounded queue.** Past `max_queue` items, callers get 503 with `Retry-After` instead of
  unbounded memory growth.
* **Graceful stop.** `stop(drain=True)` waits for queued items to be dispatched; items in a
  half-formed batch on cancellation get an error instead of hanging forever.

**Why not batch chat?** vLLM already does continuous (iteration-level) batching: it adds and removes
sequences from the running batch at every decoding step, and its scheduler knows the KV-cache
budget. A gateway-level batch would only add latency and then be split apart again. For chat the
gateway instead caps in-flight requests per backend (`max_concurrency`, an `asyncio.Semaphore`) and
queues the excess for at most `max_queue_wait_s` before trying the next backend. Batching at the
gateway pays off for models with no batcher of their own, like the DistilRoBERTa classifier and the
MiniLM embedder served by a plain FastAPI worker.

## Routing and reliability

**Candidates.** For an alias, `Router.candidates()` returns the targets ordered by strategy among
available backends (healthy and breaker not open), followed by the unavailable ones as a last
resort:

* `priority`: config order (e.g. Groq, then Ollama, then mock).
* `weighted`: nginx's smooth weighted round-robin (weights 3:1 give a,a,b,a, not a,a,a,b).
* `least_outstanding`: fewest in-flight + queued requests on this replica, random tie-break.

**Executor** (`Gateway.execute`). Walks the candidates; moving to a *different* backend is immediate.
Once every candidate has been tried, it wraps around and retries with exponential backoff and full
jitter (`uniform(0, min(cap, base·2^n))`), up to `max_attempts` in total. Only retryable errors
continue: connect errors, timeouts, 5xx, 408/409/429. Other 4xx are the client's fault: returned at
once with the upstream status, and they don't count against the breaker.

**Circuit breaker** (per backend, per replica). Closed → open after `failure_threshold` failures
within `window_s` → half-open after `cooldown_s` → one probe request → closed on success or open
again on failure. "Saturated" (no local concurrency slot) and client-side 4xx don't count: they say
nothing about the backend's health. Breaker state is deliberately not shared through Redis: every
replica sees enough traffic to trip on its own within a few requests, and sharing would put a
network hop in front of every call and couple replicas' failure modes.

**Health checks.** A background task probes every backend's health path every `interval_s`; after
`unhealthy_after` consecutive failures the backend drops to the back of the candidate list. Breakers
react to real traffic in milliseconds; health checks catch backends that receive no traffic, and let
recovery be noticed without risking user requests.

**Timeouts.** Three separate deadlines: connect (httpx), time to first token (`ttft_s`, around the
first chunk), and total (`total_s`, checked between chunks). TTFT is the one that matters for
failover: a backend that accepts the connection but never produces a token is detected in seconds,
not after the full request timeout.

### Streaming

1. The handler starts the upstream stream and waits for the **first content token** inside the
   executor. Until then a failure is invisible to the client and is retried or failed over.
2. Only after the first token does the client get `200 OK` and the SSE stream.
3. From then on there are no retries: the client has already printed some text, and a retry would
   produce different text after it. A mid-stream failure is sent as an SSE `error` event, recorded
   as a breaker failure, and the stream ends without `[DONE]`. An upstream stream that ends without
   `[DONE]` counts as such a failure too.

**Backpressure.** The relay is an async generator pulled by the ASGI server. `send()` blocks while
the client's socket buffer is full, so the gateway stops reading from the backend, and the
backend's TCP window fills. Memory per stream stays at one chunk; a slow client slows its own
upstream instead of piling a whole response into gateway memory.

**Client disconnect.** `DisconnectAwareStreamingResponse` runs the stream as a task next to a task
waiting for `http.disconnect`. On disconnect the stream task is cancelled once (plain asyncio
cancellation, not anyio's level-triggered kind, so cleanup `await`s still run). The relay's
`finally` closes the upstream httpx stream, the upstream server sees the closed connection, and vLLM
aborts the sequence and frees its KV-cache blocks. The concurrency slot is released and usage is
recorded with status 499. `test_client_disconnect_cancels_upstream` checks this over real sockets.

### Graceful shutdown

On SIGTERM (Kubernetes): a `preStop` sleep lets the Service remove the pod from its endpoints, then
uvicorn stops accepting connections and waits up to `--timeout-graceful-shutdown` for open
requests, including streams. The lifespan then marks the gateway as draining (`/readyz` → 503, new
requests → 503 so the load balancer retries elsewhere), waits for in-flight requests to reach zero,
drains the batchers, flushes queued usage rows and closes the connection pools.

## Observability

* **Metrics** (`telemetry/metrics.py`): requests by route/model/backend/status; latency histograms
  labelled with cache layer (so cache hits don't hide backend latency); TTFT; decode tokens/s;
  tokens and USD by backend; cache lookups by layer and result; USD saved; batch size and queue
  wait; breaker state, health and in-flight per backend; retries, failovers, upstream errors by
  kind; 429s by limit. The Grafana dashboard is generated by `scripts/make_dashboard.py`.
* **Traces**: FastAPI and httpx auto-instrumentation plus manual spans for `auth`, `ratelimit`,
  `cache.exact`, `cache.semantic`, `queue.concurrency`, `queue.batch`, `backend`, `backend.batch`. In
  Jaeger one trace shows where a slow request spent its time.
* **Logs**: structlog JSON, one access line per request; every line carries the request ID (taken
  from `X-Request-ID` or generated, and echoed back in the response).
* **Runtime**: `gateway_event_loop_lag_seconds` (how late a 50 ms timer fires) and
  `gateway_gc_pause_seconds` by generation. A blocked or saturated event loop slows every request on
  the replica at once, which shows up as bursts of slow requests that no single span explains; these
  two metrics say whether that is what happened. They found the GC problem described under Scaling.
* **Usage**: one row per request (tokens, latency, TTFT, cost, cache layer, status) written by a
  background task in batches of up to 200, so the hot path only does a non-blocking queue put. If
  PostgreSQL stalls, rows queue up to 100 000 and are then dropped (counted) rather than blocking
  requests.

## Scaling

The gateway is I/O-bound per request but not free: one uvicorn process per pod, scaled horizontally
by the HPA on CPU. Measured on the mock backends (docs/BENCHMARKS.md), one replica spends about 5 ms
of CPU per non-streaming request with full tracing: roughly 40% in the upstream HTTP client (httpx,
httpcore, anyio, h11, all pure Python), 20% in uvicorn/FastAPI/OpenTelemetry wrappers, 10% each in the
access log and the Redis calls. That puts the ceiling of one process near 130 requests/s on a laptop
core. For LLM traffic, where one GPU serves tens of requests per second, that is plenty; beyond it,
add replicas.

Three things keep a replica healthy near and past that ceiling:

* **`gc.freeze()` after startup.** Full (generation 2) collections walk every tracked object, and most
  of the heap is long-lived startup state: modules, Pydantic schemas, ORM mappers, clients. Those
  pauses took 90-250 ms and stalled every in-flight request at once (visible as bursts in the traces).
  Freezing the startup heap moves it out of the collector's reach: gen-2 pauses dropped to ~13 ms and
  p99 overhead roughly halved.
* **Load shedding on event-loop lag.** Past saturation an open-loop arrival rate builds an unbounded
  queue inside the event loop: every request needs dozens of loop iterations and each iteration gets
  slower, so p50 went from 30 ms to 2.7 s. A smoothed loop lag above `GATEWAY_SHED_LOOP_LAG_MS`
  (default 20 ms; a healthy replica runs at ~1 ms) makes the outermost ASGI middleware answer new
  `/v1` POSTs with `503` + `Retry-After: 1` *before reading the body*, so a rejection costs far less
  than a request. nginx retries 503s on another replica (`proxy_next_upstream ... non_idempotent`;
  safe because a 503 here means no work was done). Lag is the right signal for CPU saturation in an
  async server, where in-flight counts mix cheap long streams with expensive short calls. The
  controller is deliberately simple and over-sheds a little (see the benchmark); an adaptive
  concurrency limit (gradient/AIMD on latency) would hold goodput closer to capacity.
* **Declaring `sniffio`.** httpcore runs `import sniffio` on every connection-pool operation. Newer
  httpx no longer depends on it, and a failed import is not cached, so without it every request
  rescanned `sys.path` on disk: ~15% of CPU, invisible in development because a dev-only dependency
  installs it.

| Concern | Behaviour with N replicas |
|---|---|
| Rate limits | Exact: one shared Redis bucket. |
| Exact / semantic cache | Shared. |
| API keys | Shared; revocation clears the Redis auth cache, so it applies on all replicas at once. |
| Circuit breakers | Per replica; each trips on its own traffic. |
| Concurrency caps | Per replica: a backend's effective cap is N × `max_concurrency`. Set it per pod accordingly. |
| Micro-batches | Per replica: larger batches come from fewer replicas or more load per replica. |

Redis is the shared dependency on the hot path (one `GET` for the auth cache, one `EVALSHA`, one
cache `GET`, and on a miss a `SET`). At high load it can be sharded: the bucket keys use a
`{key_id}` hash tag, so both of a key's buckets stay in one Redis Cluster slot and the script stays
single-slot.

## What I'd do next

* Cost-aware routing: the cheapest backend whose recent p95 TTFT is under the alias's target.
* Per-tenant quotas in dollars (a third bucket charged in micro-dollars).
* Canary routing: send 5% of an alias to a new model version and compare error rate and latency
  from the existing metrics, with automatic rollback.
* Alembic migrations instead of `create_all`; partitioning the usage table by month.
* A faster upstream client (aiohttp, or httpx over a compiled transport): the pure-Python HTTP stack
  is the largest single CPU cost per request.
* Adaptive concurrency limits instead of a fixed loop-lag threshold for load shedding.
* Shared ("distributed") health status, so a new replica doesn't need its own failures to learn
  that a backend is down.
