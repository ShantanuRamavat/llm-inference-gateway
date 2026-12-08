#!/usr/bin/env bash
# Benchmark 2 sweep: batching off, then on at several max_wait_ms values, one k6 run each.
# Run against ONE gateway replica (the admin call retunes only the replica that receives it):
#   docker compose -f deploy/docker-compose.yml up -d --scale gateway=1
#   bash scripts/batching_sweep.sh
set -euo pipefail
BASE_URL=${BASE_URL:-http://localhost:8080}
ADMIN_TOKEN=${ADMIN_TOKEN:-change-me-admin-token}
VUS=${VUS:-64}
DURATION=${DURATION:-30s}
mkdir -p results

set_batching() {
  curl -fsS -X POST "$BASE_URL/admin/backends/classifier/batching" \
    -H "Authorization: Bearer $ADMIN_TOKEN" -H "Content-Type: application/json" -d "$1" >/dev/null
}

set_batching '{"enabled": false}'
k6 run -q -e VUS="$VUS" -e DURATION="$DURATION" -e LABEL=off loadtests/batching.js

for wait in 1 2 5 10 20; do
  set_batching "{\"enabled\": true, \"max_wait_ms\": $wait, \"max_batch_size\": 32}"
  k6 run -q -e VUS="$VUS" -e DURATION="$DURATION" -e LABEL="wait${wait}ms" loadtests/batching.js
done
set_batching '{"enabled": true, "max_wait_ms": 5}'
echo "Summaries written to results/batching-*.json"
