#!/usr/bin/env bash
# Run the k6 benchmarks from inside the Compose network (so host port-forwarding doesn't distort
# latency), using the grafana/k6 image: no local k6 install needed. Summaries go to results/.
#
#   docker compose -f deploy/docker-compose.yml up -d --build
#   bash scripts/run_benchmarks.sh [overhead|batching|cache|failover|scaleout|all]
set -euo pipefail
export MSYS_NO_PATHCONV=1  # Git Bash on Windows: don't rewrite /w paths

ROOT=$(cd "$(dirname "$0")/.." && pwd -W 2>/dev/null || pwd)
COMPOSE="docker compose -f deploy/docker-compose.yml"
NET=${NET:-llm-gateway_default}
K6_IMAGE=${K6_IMAGE:-grafana/k6:0.54.0}
ADMIN_TOKEN=${ADMIN_TOKEN:-change-me-admin-token}
mkdir -p results

k6() {
  # A crossed k6 threshold must not abort the remaining benchmarks: report it and carry on.
  docker run --rm -i --network "$NET" -v "$ROOT:/w" -w /w \
    -e BASE_URL="${BASE_URL:-http://lb:8080}" -e MOCK_URL=http://mock-backend-a:9000 \
    -e MOCK_A_URL=http://mock-backend-a:9000 -e ADMIN_TOKEN="$ADMIN_TOKEN" -e API_KEY="$API_KEY" \
    "$K6_IMAGE" run --quiet "${K6_ARGS[@]}" || echo "(k6 exited with $?: thresholds crossed, see above)"
}

admin() {  # admin METHOD PATH [JSON] -- through the load balancer
  curl -fsS -X "$1" "http://localhost:8080$2" -H "Authorization: Bearer $ADMIN_TOKEN" \
    -H "Content-Type: application/json" ${3:+-d "$3"}
}

bench_key() {
  # The bootstrap key allows 600 req/min; benchmarks get their own effectively unlimited key so they
  # measure the gateway rather than the limiter (scale_out.js creates its own limited key).
  admin POST /admin/keys '{"name":"benchmarks","requests_per_minute":100000000,"tokens_per_minute":1000000000}' \
    | python -c "import sys, json; print(json.load(sys.stdin)['key'])"
}

mock_reset() {
  for port in 9001 9002; do
    curl -fsS -X POST "http://localhost:$port/admin/config" -H "Content-Type: application/json" \
      -d '{"ttft_ms":150,"token_ms":15,"jitter":0.2,"error_rate":0,"hang_rate":0,"midstream_rate":0}' >/dev/null
    curl -fsS -X POST "http://localhost:$port/admin/outage" -H "Content-Type: application/json" -d '{"down":false}' >/dev/null
  done
}

replicas() {
  $COMPOSE up -d --scale gateway="$1" --no-recreate gateway >/dev/null
  sleep 8  # let nginx and Prometheus re-resolve the replicas
  for _ in $(seq 1 60); do curl -fsS http://localhost:8080/readyz >/dev/null 2>&1 && return; sleep 2; done
}

overhead() {
  echo "== 1. overhead (direct to mock vs through the gateway, no load balancer)"
  replicas 1
  K6_ARGS=(-e RATE="${RATE:-100}" -e DURATION="${DURATION:-60s}" loadtests/overhead.js)
  BASE_URL=http://gateway:8000 k6
  mock_reset
}

batching() {
  echo "== 2. batching sweep (one replica)"
  replicas 1
  admin POST /admin/backends/classifier/batching '{"enabled": false}' >/dev/null
  K6_ARGS=(-e VUS="${VUS:-64}" -e DURATION="${BDURATION:-30s}" -e LABEL=off loadtests/batching.js); k6
  for wait in 1 2 5 10 20; do
    admin POST /admin/backends/classifier/batching "{\"enabled\": true, \"max_wait_ms\": $wait, \"max_batch_size\": 32}" >/dev/null
    K6_ARGS=(-e VUS="${VUS:-64}" -e DURATION="${BDURATION:-30s}" -e LABEL="wait${wait}ms" loadtests/batching.js); k6
  done
  admin POST /admin/backends/classifier/batching '{"enabled": true, "max_wait_ms": 5}' >/dev/null
}

cache() {
  echo "== 3. cache-heavy replay"
  K6_ARGS=(-e RATE="${RATE:-50}" -e DURATION="${DURATION:-60s}" loadtests/cache_heavy.js); k6
}

failover() {
  echo "== 4. failover (mock-a down for 30 s at t=30 s)"
  mock_reset
  K6_ARGS=(--out csv=results/failover.csv -e RATE="${RATE:-50}" loadtests/failover.js); k6
  mock_reset
}

scaleout() {
  for n in 1 3; do
    echo "== 5. scale-out with $n replica(s)"
    replicas "$n"
    K6_ARGS=(-e LIMIT_RPM="${LIMIT_RPM:-600}" -e DURATION_S="${DURATION_S:-60}" loadtests/scale_out.js)
    k6 || true  # a threshold failure here would mean the limit leaked: keep the summary either way
    cp results/scale-out.json "results/scale-out-${n}.json"
  done
  replicas 1
}

API_KEY=${API_KEY:-$(bench_key)}

case "${1:-all}" in
  overhead) overhead ;; batching) batching ;; cache) cache ;; failover) failover ;; scaleout) scaleout ;;
  all) overhead; batching; cache; failover; scaleout ;;
  *) echo "unknown benchmark: $1"; exit 2 ;;
esac
