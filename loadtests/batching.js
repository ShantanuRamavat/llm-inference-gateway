// Benchmark 2: classifier throughput and latency, closed loop (VUS concurrent clients, no think time).
// Run once per setting; scripts/batching_sweep.sh toggles batching between runs via the admin API.
//   k6 run -e VUS=64 -e LABEL=off loadtests/batching.js
import http from 'k6/http';
import { check } from 'k6';
import { BASE_URL, headers, summaryTo } from './lib/common.js';

export const options = {
  vus: Number(__ENV.VUS || 64),
  duration: __ENV.DURATION || '30s',
  summaryTrendStats: ['avg', 'p(50)', 'p(95)', 'p(99)', 'max'],
  thresholds: { http_req_failed: ['rate<0.01'] },
};

export default function () {
  const r = http.post(`${BASE_URL}/v1/classify`,
    JSON.stringify({ model: 'inclination', input: `The senator said the budget plan ${__VU}-${__ITER} was fair.` }),
    { headers });
  check(r, { ok: (x) => x.status === 200 });
}

export const handleSummary = summaryTo(`batching-${__ENV.LABEL || 'run'}`);
