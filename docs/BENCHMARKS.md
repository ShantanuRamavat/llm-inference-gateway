# Benchmarks

Each benchmark lists how to rerun it. Numbers come from the hardware listed below; rerun on your own
machine before quoting them, and record the hardware alongside.

> **Read the numbers with their setup in mind.** Chat traffic goes to the **mock backends**, so
> sections 1, 3, 4, 5 and 6 measure the *gateway* (overhead, caching, failover, rate limits,
> overload), not a model. Section 2 runs a **real DistilRoBERTa classifier on CPU**, and the
> semantic cache in section 3 uses **real MiniLM embeddings**. Nothing here measures model quality
> or GPU throughput.

## Hardware

AMD Ryzen 7 4800H laptop (8 cores / 16 threads), 16 GB RAM, Windows 11, Docker Desktop 29.6 on the
WSL2 VM (16 vCPUs, 7.4 GB). Every container, k6 included, ran on that one machine; k6 ran inside the
Compose network (`scripts/run_benchmarks.sh`) so host port-forwarding doesn't distort latency. One
gateway replica unless stated otherwise, full OpenTelemetry tracing to Jaeger on.

Run on 2026-12-07 after the performance fixes described in [DESIGN.md](DESIGN.md#scaling). The
runs from 2026-12-06, before those fixes, are quoted as the *baseline* where the comparison matters.

```bash
docker compose -f deploy/docker-compose.yml up -d --build
bash scripts/run_benchmarks.sh all          # or: overhead | batching | cache | failover | scaleout
```

Docker Desktop on a laptop is a noisy place to measure tails: repeated runs of the same benchmark
moved p95 by up to ±40%. Where that matters, the table gives the range over three runs.

## 1. Gateway overhead

Same request at 100 requests/s for 60 s, first straight to the mock backend (fixed 20 ms response,
no jitter), then through the gateway: auth, rate limit, cache lookup (bypassed: temperature 0.7),
routing, upstream call, usage recording. `bash scripts/run_benchmarks.sh overhead`.

| | p50 | p95 | p99 |
|---|---|---|---|
| Direct to mock | 21.4 ms | 22.3 ms | 22.6 ms |
| Through the gateway, median of 3 runs | 32.6 ms | 59.3 ms | 83.5 ms |
| (range over the 3 runs) | 31.9-37.8 | 57.9-97.0 | 73.2-181.7 |
| **Gateway overhead** (median) | **+11 ms** | **+37 ms** | **+61 ms** |
| Baseline overhead (before the fixes) | +16 ms | +170 ms | +390 ms |

Zero failed requests in every run. Where the tail went:

| Fix | Effect (100 rps, one run each) |
|---|---|
| Declare `sniffio` (httpcore re-tried a failed import on every pool operation: ~15% of CPU) | p95 overhead 115 → 55 ms |
| Event-loop lag and GC pause metrics showed gen-2 GC pauses of 90-250 ms stalling every in-flight request; `gc.freeze()` after startup | gen-2 pause 91 → 13 ms; p99 163 → 95 ms; no loop stall over 50 ms |

**Capacity of one replica.** About 5 ms of CPU per non-streaming request (40% of it in the
pure-Python HTTP client) puts the ceiling between 100 and 150 requests/s on one core of this
laptop. Section 6 shows what happens past it.

## 2. Micro-batching (classifier)

The `inclination` classifier behind the gateway's micro-batcher, with a **real DistilRoBERTa model
on CPU** (PyTorch 2.15, `TORCH_THREADS=4`), one forward pass at a time. The weights are a public
DistilRoBERTa-base fine-tune (`j-hartmann/emotion-english-distilroberta-base`, 6 layers, 82M
parameters) served under the `inclination` alias: the same architecture as the Inclination model,
so a forward pass costs the same; only the label head differs. Inputs are one short sentence each
(about 12 tokens). To rerun, put a model directory at `$MODEL_HOST_DIR/inclination-distilroberta`, then:

```bash
WITH_MODEL=true WORKER_MODE=real TORCH_THREADS=4 MODEL_HOST_DIR=/path/to/models \
  docker compose -f deploy/docker-compose.yml up -d --build classifier
bash scripts/run_benchmarks.sh batching
```

**What a forward pass costs** (straight to the worker, median of 15 calls):

| Batch size | 1 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| Time per pass | 25 ms | 49 ms | 73 ms | 122 ms | 246 ms |
| Items/s | 40 | 82 | 109 | 131 | 130 |

Unlike a GPU, a CPU gains little past a batch of 16: the fixed cost of a pass is small next to the
per-item cost. Fed one batch at a time, the model gains about 3.3× from batching on this machine.

**Through the whole stack** (k6, 64 closed-loop clients, one input per request, 30 s per setting,
`max_batch_size` 32; median of 3 runs, range of throughput in brackets; throughput counts
successful requests only):

| Batching | Throughput | p50 | p95 | p99 | Shed (503) |
|---|---|---|---|---|---|
| off | 32 req/s [27-34] | 1960 ms | 2226 ms | 2406 ms | 0% |
| `max_wait_ms` 1 | 98 req/s [82-107] | 636 ms | 784 ms | 877 ms | 0.8% |
| `max_wait_ms` 2 | 84 req/s [79-106] | 737 ms | 927 ms | 1025 ms | 4.8% |
| **`max_wait_ms` 5 (default)** | **99 req/s [82-101]** | **622 ms** | **758 ms** | **872 ms** | 0.6% |
| `max_wait_ms` 10 | 99 req/s [97-104] | 630 ms | 735 ms | 849 ms | 0% |
| `max_wait_ms` 20 | 97 req/s [93-97] | 656 ms | 789 ms | 880 ms | 0.8% |

**Batching triples throughput (32 → 99 req/s) and cuts p50 latency from 1.96 s to 0.62 s.**
Every `max_wait_ms` from 1 to 20 lands in the same place because with 64 clients batches fill to
32 long before the deadline; the 2 ms row is noise from this laptop (one of its three runs shed
10%). The shedding is the gateway protecting itself: the model and the gateway share the same
8 cores. With PyTorch on 8 threads instead of 4, the worker is faster (190 items/s at batch 32) but
starves the gateway's event loop, and 6-23% of requests were shed. On a separate machine or a GPU
that contention goes away.

**The batcher alone** (`python scripts/batching_curve.py --worker-url http://localhost:8001`: the
gateway's `ClassifierBackend` + `MicroBatcher` driving the same worker, no HTTP front end, 20 s per
point):

| Clients | Batching | Throughput | p50 | p99 | Avg batch |
|---|---|---|---|---|---|
| 4 | off | 33 req/s | 120 ms | 179 ms | 1.0 |
| 4 | 5 ms | 62 req/s | 64 ms | 84 ms | 4.0 |
| 4 | 20 ms | 50 req/s | 79 ms | 104 ms | 4.0 |
| 64 | off | 33 req/s | 1931 ms | 2068 ms | 1.0 |
| 64 | 1 ms | 153 req/s | 415 ms | 463 ms | 32.0 |
| 64 | 5 ms | 158 req/s | 392 ms | 556 ms | 32.0 |
| 64 | 20 ms | 172 req/s | 367 ms | 421 ms | 32.0 |

![Batching curve](img/batching_curve.png)

Without the gateway's HTTP front end, batching gives 4.8× (33 → 158 req/s) at the default wait,
more than the 3.3× of the forward-pass table, because the batcher keeps two batches
in flight (`max_concurrent_batches: 2`) and so overlaps HTTP and tokenization with the forward
pass. With 4 clients, a long wait only adds latency: batches can never grow past 4.

An earlier run with the worker in fake mode (a pass costing 20 ms + 0.6 ms per item, the shape of
a GPU) gave 20× in the batcher alone; those results are in `results/fake-worker-2026-12-07/`. The
real CPU model gains less because its per-item cost is far higher.

## 3. Cache-heavy traffic

60 s at 50 requests/s of replayed traffic: a pool of popular prompts asked again and again,
some as near-duplicates (case, punctuation, trailing spaces), plus 20% one-off prompts (distinct
questions built from templates and topic pairs). Misses stream from the mock (150 ms to first token,
15 ms per token). The semantic layer uses **real `all-MiniLM-L6-v2` embeddings** from the classifier
worker. Cold cache at the start of each run; median of 3 runs. `bash scripts/run_benchmarks.sh cache`.

| Answered by | Share of requests | p50 | p95 | p99 |
|---|---|---|---|---|
| **Exact cache (Redis)** | 78.9% | **5.4 ms** | 14 ms | 25 ms |
| Upstream (miss) | 21% | 650 ms | 703 ms | 946 ms |

**Exact hits are served in about 5 ms** (p95 14 ms) and 78% of upstream calls, and their cost,
were avoided. Run-to-run the exact-hit p50 stayed between 5.2 and 5.4 ms; p99 was 24-25 ms in two
runs and 89 ms in the third, which also shed 2% of requests in its first seconds, when every
prompt is a miss that also needs an embedding and a Qdrant write.

Normalization folds the near-duplicates here (case, punctuation, whitespace) into the exact key, so
the semantic layer barely fires in this test (0-2 hits per run). To measure it, a separate probe
primes the 10 popular prompts, then sends 60 rewordings that the exact key cannot fold
("Quick question: …", "… Thanks!", "Hey, …"), one at a time:

| Answered by | Requests | p50 | p95 |
|---|---|---|---|
| **Semantic cache (Qdrant, cosine ≥ 0.95)** | 50 of 60 | **33 ms** | 36 ms |
| Exact cache (same probe) | 10 | 7 ms | 7 ms |
| Upstream (miss) | 10 of 60 | 905 ms | 921 ms |

**Semantic hits are served in about 33 ms**, most of it the MiniLM embedding on CPU. 50 of the 60
rewordings matched; the 10 that didn't were a single rewording style ("I was wondering, …") that
falls below 0.95.

**A blind spot this found.** The first version of the test generated one-off prompts as "One-off
question number <random>". With real embeddings those score 0.93-0.99 against each other, and the
semantic layer answered unrelated prompts with each other's responses (436 "hits" in one run).
Swapped word order is just as bad: "How does A affect B?" and "How does B affect A?" score 0.997.
Embeddings of short prompts ignore numbers and word order, so a cosine threshold alone cannot tell
those apart; see [DESIGN.md](DESIGN.md#caching). The test now uses distinct questions (the closest
pair of 600 sampled one-offs scores 0.92) and never sends both orders of a pair.

## 4. Failover

Steady 50 requests/s on `mock-chat` (priority routing: mock-a, then mock-b). At t = 30 s mock-a goes
down for 30 s via its outage endpoint, then recovers. `bash scripts/run_benchmarks.sh failover`, then
`python scripts/analyze_failover.py results/failover.csv` for the per-second table.

| Phase | Requests | Failed | p50 | p95 | p99 | max |
|---|---|---|---|---|---|---|
| Before (0-30 s) | 1469 | 0 | 627 ms | 660 ms | 671 ms | 722 ms |
| mock-a down (30-60 s) | 1500 | 0 | 627 ms | 661 ms | 744 ms | 938 ms |
| first 3 s of the outage | 151 | 0 | 636 ms | 822 ms | 914 ms | 938 ms |
| After (60-90 s) | 1532 | 0 | 626 ms | 657 ms | 667 ms | 682 ms |

**4501 requests, 0 errors.** The client never saw the outage. In its first seconds, requests that
hit mock-a got a 5xx (25 in total), which counts against the breaker, and were retried on mock-b
before the first token, costing about 160 ms at p95. Once the breaker opened, traffic went straight
to mock-b and latency returned to normal for the rest of the outage.

## 5. Scale-out: rate limits across replicas

One API key limited to 600 requests/minute, driven at 3× that (30 requests/s) for 60 s through
nginx, with 1 and then 3 gateway replicas. The bucket starts full, so the most a correct limiter
can admit in 60 s is 600 + 600 = 1200. `bash scripts/run_benchmarks.sh scaleout`.

| Replicas | Sent | Admitted (200) | Rejected (429) | Budget |
|---|---|---|---|---|
| 1 | 1800 | 1199 | 601 | ≤ 1200 |
| 3 | 1801 | 1199 | 602 | ≤ 1200 |

The limit holds exactly across replicas because the token buckets live in Redis and are updated
atomically by one Lua script: three replicas admit the same 1199 as one. A per-process limiter
would have admitted up to 3× the budget.

## 6. Overload: one replica past its ceiling

The overhead test at 250 requests/s for 25 s against one replica, twice its capacity
(`RATE=250 DURATION=25s bash scripts/run_benchmarks.sh overhead`; set `GATEWAY_SHED_LOOP_LAG_MS=0`
in the environment to turn shedding off):

| | p50 | p95 | Served | Dropped by k6 (no free VU) |
|---|---|---|---|---|
| No load shedding | 2753 ms | 8411 ms | everything, slowly | 3459 |
| Shed at 20 ms event-loop lag | **33 ms** | 1226 ms | ~95 req/s; 62% got a fast 503 | 85 |

Without shedding, an open-loop arrival rate above capacity builds an unbounded queue *inside* the
event loop, and everyone waits seconds. With it, the replica answers what it can at normal speed
and turns the rest away in microseconds with `Retry-After: 1`, which nginx retries on another
replica. The controller over-sheds: it admits ~95 req/s against a ~130 req/s ceiling, because the
smoothed lag reacts after the fact and then stays high until the backlog drains. An adaptive
concurrency limit would hold goodput closer to capacity (DESIGN.md, *What I'd do next*). At normal
load it never triggered: 0 sheds in every 100 req/s run.
