# LLM Inference Gateway

A self-hosted gateway that gives apps **one OpenAI-compatible API in front of many model backends**
(vLLM, Ollama, Groq/OpenAI, a custom DistilRoBERTa classifier), and handles **micro-batching,
distributed rate limits, two-level caching, failover and metrics** for them. Apps change only their
`base_url`.

```
client ──► LB ──► gateway replica (stateless) ──► vLLM · Ollama · Groq · classifier · mock
                  1 auth → 2 rate limit → 3 cache → 4 route → 5 batch/stream → 6 record
                     │          │            │                                  │
                     └── Redis (keys, buckets, exact cache) · Qdrant (semantic cache) · PostgreSQL (keys, usage)
```

It fixes four problems teams hit once they call several LLMs:

| Problem | What the gateway does |
|---|---|
| One noisy user eats the GPU | Per-key token buckets (requests/min and tokens/min) in Redis, atomic across replicas via a Lua script; per-backend concurrency caps |
| The same prompt is paid for many times | Exact cache (SHA-256 of the normalized request) + semantic cache (MiniLM embeddings in Qdrant, cosine ≥ 0.95) |
| One backend outage breaks the app | Priority/weighted/least-outstanding routing, circuit breakers, retries with jittered backoff before the first token, TTFT timeouts |
| Nobody can see latency or cost | Prometheus + Grafana (latency, TTFT, tokens/s, cache hit ratio, $ saved, batch sizes, breaker state), OpenTelemetry traces in Jaeger, a usage table per key |

Design decisions and trade-offs: [docs/DESIGN.md](docs/DESIGN.md). Measured numbers: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Quick start (Docker Compose)

```bash
cp .env.example .env                       # optional: GROQ_API_KEY, OLLAMA_*, VLLM_*
docker compose -f deploy/docker-compose.yml up -d --build
curl localhost:8080/readyz
```

The stack runs with no GPU and no API keys: two **mock LLM backends** stream fake tokens with tunable
latency, errors and outages, and the classifier worker runs in fake mode with realistic batch
timing. Real backends switch on through `.env`.

| URL | What |
|---|---|
| http://localhost:8080 | Gateway (nginx in front of the replicas) |
| http://localhost:3000 | Grafana, dashboard **LLM Gateway** |
| http://localhost:16686 | Jaeger traces |
| http://localhost:9090 | Prometheus |
| http://localhost:9001, :9002 | Mock backends A and B (chaos knobs under `/admin`) |

Use it from any OpenAI SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="gw-dev-key-change-me")
stream = client.chat.completions.create(
    model="mock-chat",  # an alias from config/gateway.yaml
    messages=[{"role": "user", "content": "Hello!"}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="")
```

```bash
KEY=gw-dev-key-change-me ADMIN=change-me-admin-token

# chat (add "stream": true for SSE). temperature 0 makes it cacheable: run it twice, watch X-Gateway-Cache.
curl -si localhost:8080/v1/chat/completions -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"mock-chat","temperature":0,"messages":[{"role":"user","content":"What is a token bucket?"}]}'

# your own classifier, micro-batched
curl -s localhost:8080/v1/classify -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"inclination","input":["Taxes should be lower.","We need more public transit."]}'

# admin: create a key with its own limits, check usage, see backend health and breakers
curl -s -XPOST localhost:8080/admin/keys -H "Authorization: Bearer $ADMIN" -H "Content-Type: application/json" \
  -d '{"name":"nexus-research","requests_per_minute":120,"tokens_per_minute":60000}'
curl -s "localhost:8080/admin/usage?key=nexus-research" -H "Authorization: Bearer $ADMIN"
curl -s localhost:8080/admin/backends -H "Authorization: Bearer $ADMIN"

# chaos: take mock A down for 30 s and watch traffic fail over (Grafana → Reliability row)
curl -s -XPOST localhost:9001/admin/outage -H "Content-Type: application/json" -d '{"seconds":30}'
```

Scale out: `docker compose -f deploy/docker-compose.yml up -d --scale gateway=3`. nginx re-resolves the
replicas every few seconds; rate limits still hold because the buckets live in Redis.

## API

| Endpoint | |
|---|---|
| `POST /v1/chat/completions` | OpenAI chat, `stream: true` supported (SSE); `Cache-Control: no-cache` bypasses the cache |
| `POST /v1/embeddings` | OpenAI embeddings; micro-batched for backends with `batching.enabled` |
| `POST /v1/classify` | `{"model": "inclination", "input": str \| [str]}` → labels and scores, micro-batched |
| `GET /v1/models` | Aliases from the config |
| `POST /admin/keys` · `GET /admin/keys` · `DELETE /admin/keys/{id}` | API keys (plaintext shown once; SHA-256 stored) |
| `GET /admin/usage?key=<id or name>&since=<ISO time>` | Requests, tokens, cost, cache hits, errors by model |
| `GET /admin/backends` | Health, breaker state, in-flight, batcher stats |
| `POST /admin/backends/{name}/batching` | Retune batching at runtime (`enabled`, `max_batch_size`, `max_wait_ms`) |
| `GET /metrics` · `/healthz` · `/readyz` | Prometheus, liveness, readiness (503 while draining) |

Response headers: `X-Request-ID`, `X-Gateway-Backend`, `X-Gateway-Cache` (`miss`/`exact`/`semantic`/`bypass`),
`X-RateLimit-Remaining-Requests/Tokens`; 429s carry `Retry-After`. A replica that is draining, or whose
event loop is saturated (`GATEWAY_SHED_LOOP_LAG_MS`, default 20 ms), answers `503` with `Retry-After: 1`
before doing any work, and nginx retries it on another replica.

## Configuration

Backends and model aliases live in [config/gateway.yaml](config/gateway.yaml) (`${VAR:-default}` is
expanded from the environment; a backend whose `api_key_env` is empty or `enabled: false` is skipped,
along with targets that point at it):

```yaml
models:
  fast-chat:
    kind: chat
    strategy: priority            # or weighted / least_outstanding
    targets:
      - { backend: groq,   model: llama-3.1-8b-instant }
      - { backend: ollama, model: llama3.2 }
      - { backend: mock-a, model: mock-llm }
```

Process settings are `GATEWAY_*` environment variables ([gateway/config.py](gateway/config.py)):
`GATEWAY_REDIS_URL`, `GATEWAY_DATABASE_URL`, `GATEWAY_QDRANT_URL`, `GATEWAY_ADMIN_TOKEN`,
`GATEWAY_BOOTSTRAP_API_KEY`, `OTEL_EXPORTER_OTLP_ENDPOINT`, ...

**Using the real classifier.** Put the fine-tuned DistilRoBERTa (a Hugging Face model directory) in
`classifier/models/inclination-distilroberta/`, then
`WITH_MODEL=true WORKER_MODE=real docker compose -f deploy/docker-compose.yml up -d --build classifier`.
The same worker serves `all-MiniLM-L6-v2` embeddings for the semantic cache. On a CPU shared with the
gateway, set `TORCH_THREADS=4` (or about half the cores) so the model doesn't starve the gateway.

## Development

Uses [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync                                   # creates .venv
uv run pytest tests/unit                  # ~90 tests, no Docker (fakeredis, in-memory Qdrant, in-process mocks)
uv run pytest tests/integration           # Testcontainers Redis/PostgreSQL + live uvicorn servers
uv run ruff check . && uv run ruff format --check . && uv run mypy

# run the gateway locally against the compose stores
uv run uvicorn gateway.main:app --factory --reload
```

Load tests use [k6](https://k6.io) (`loadtests/`): `smoke`, `steady`, `spike`, `overhead`, `batching`,
`cache_heavy`, `failover`, `scale_out`. Without a local k6, run it in Docker:
`docker run --rm -i --network host -v "$PWD:/w" -w /w grafana/k6 run loadtests/smoke.js`.

## Kubernetes

A Helm chart lives in [deploy/helm/llm-gateway](deploy/helm/llm-gateway): Deployment with readiness, liveness
and startup probes, a preStop drain, an HPA (CPU, fast scale-up and slow scale-down), a PDB, a
ConfigMap generated from `values.yaml`, and optional in-cluster Redis/PostgreSQL/Qdrant and mocks for demos.

```bash
bash deploy/kind/up.sh         # kind cluster + metrics-server + chart; gateway on http://localhost:8088
```

## CI/CD

[.github/workflows/ci.yml](.github/workflows/ci.yml): on every PR, ruff, mypy, unit tests and Testcontainers
integration tests, then both Docker images are built. On merge to `main`, the images go to GHCR, a k6 smoke
test runs against the Compose stack, and `helm upgrade` deploys if a `KUBECONFIG` secret is set.

## Layout

```
gateway/        api/ auth/ ratelimit/ cache/ routing/ batching/ backends/ storage/ telemetry/ core.py main.py
mock_backend/   fake streaming LLM with latency, error, hang, mid-stream-failure and outage knobs
classifier/     DistilRoBERTa + MiniLM worker (real or fake mode)
config/         gateway.yaml: backends and model aliases
deploy/         docker-compose.yml, nginx, Prometheus, grafana/dashboard.json, helm/, kind/
loadtests/      k6 scripts
scripts/        batching benchmark, failover analysis, dashboard generator
tests/          unit/ (no Docker) and integration/ (Testcontainers, live servers)
docs/           DESIGN.md, BENCHMARKS.md
```
