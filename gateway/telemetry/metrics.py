"""Prometheus metrics. Each replica exposes its own /metrics; Prometheus aggregates across replicas."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120)
FAST_BUCKETS = (0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1)

REQUESTS = Counter(
    "gateway_requests_total",
    "Requests handled, by route, model alias, backend and HTTP status",
    ["route", "model", "backend", "status"],
)
REQUEST_LATENCY = Histogram(
    "gateway_request_latency_seconds",
    "End-to-end request latency inside the gateway",
    ["route", "model", "backend", "cache"],
    buckets=LATENCY_BUCKETS,
)
TTFT = Histogram(
    "gateway_ttft_seconds",
    "Time to first token for streamed chat completions",
    ["model", "backend"],
    buckets=LATENCY_BUCKETS,
)
TOKENS_PER_SECOND = Histogram(
    "gateway_stream_tokens_per_second",
    "Decode speed per stream (completion tokens / time after first token)",
    ["model", "backend"],
    buckets=(1, 5, 10, 25, 50, 100, 200, 400, 800, 1600),
)
TOKENS = Counter("gateway_tokens_total", "Tokens processed", ["model", "backend", "type"])
COST = Counter("gateway_cost_usd_total", "Estimated upstream spend in USD", ["model", "backend"])

CACHE_LOOKUPS = Counter("gateway_cache_lookups_total", "Cache lookups", ["layer", "result"])
CACHE_SAVED_USD = Counter("gateway_cache_saved_usd_total", "Estimated USD saved by cache hits", ["layer"])
CACHE_HIT_LATENCY = Histogram(
    "gateway_cache_hit_latency_seconds",
    "Latency of requests answered from cache",
    ["layer"],
    buckets=FAST_BUCKETS,
)

BATCH_SIZE = Histogram(
    "gateway_batch_size",
    "Items per dispatched micro-batch",
    ["batcher"],
    buckets=(1, 2, 4, 8, 16, 24, 32, 48, 64, 128),
)
BATCH_QUEUE_WAIT = Histogram(
    "gateway_batch_queue_wait_seconds",
    "Time an item waited in the micro-batch queue",
    ["batcher"],
    buckets=FAST_BUCKETS,
)
BATCH_QUEUE_DEPTH = Gauge("gateway_batch_queue_depth", "Items waiting in a micro-batch queue", ["batcher"])

BREAKER_STATE = Gauge(
    "gateway_circuit_breaker_state", "Circuit breaker state: 0 closed, 1 half-open, 2 open", ["backend"]
)
BACKEND_HEALTHY = Gauge("gateway_backend_healthy", "1 if the last health checks passed", ["backend"])
BACKEND_INFLIGHT = Gauge("gateway_backend_inflight", "Requests in flight or queued per backend", ["backend"])
CONCURRENCY_WAIT = Histogram(
    "gateway_concurrency_wait_seconds",
    "Time spent waiting for a backend concurrency slot",
    ["backend"],
    buckets=FAST_BUCKETS,
)
UPSTREAM_ERRORS = Counter("gateway_upstream_errors_total", "Upstream failures by kind", ["backend", "kind"])
RETRIES = Counter("gateway_retries_total", "Upstream attempts beyond the first", ["model"])
FAILOVERS = Counter("gateway_failovers_total", "Requests served by a non-first candidate", ["model"])

RATE_LIMITED = Counter("gateway_ratelimit_rejections_total", "Requests rejected with 429", ["limit"])
INFLIGHT_REQUESTS = Gauge("gateway_inflight_requests", "Requests currently being served by this replica")

# Runtime health. A stalled event loop delays every request on the replica at once, so it shows up as
# bursts of slow requests that no single span explains; these two metrics say whether that happened.
EVENT_LOOP_LAG = Histogram(
    "gateway_event_loop_lag_seconds",
    "How late a periodic event-loop timer fired (time the loop was blocked or saturated)",
    buckets=FAST_BUCKETS,
)
GC_PAUSE = Histogram(
    "gateway_gc_pause_seconds", "Python garbage-collector pauses", ["generation"], buckets=FAST_BUCKETS
)
LOAD_SHED = Counter(
    "gateway_load_shed_total", "Requests rejected with 503 because this replica's event loop was saturated"
)
