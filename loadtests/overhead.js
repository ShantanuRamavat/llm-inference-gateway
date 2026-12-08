// Benchmark 1: gateway overhead. The same request at the same rate, straight to the mock backend
// versus through the gateway (auth + rate limit + cache lookup + routing + recording).
// The cache is bypassed (temperature 0.7) so every gateway request goes upstream.
//   k6 run -e RATE=100 loadtests/overhead.js
import http from 'k6/http';
import { check } from 'k6';
import { BASE_URL, headers, summaryTo } from './lib/common.js';

const MOCK_URL = __ENV.MOCK_URL || 'http://localhost:9001';
const RATE = Number(__ENV.RATE || 100);
const DURATION = __ENV.DURATION || '1m';

export const options = {
  scenarios: {
    direct: { executor: 'constant-arrival-rate', rate: RATE, timeUnit: '1s', duration: DURATION,
              preAllocatedVUs: 50, maxVUs: 400, exec: 'direct', tags: { target: 'direct' } },
    gateway: { executor: 'constant-arrival-rate', rate: RATE, timeUnit: '1s', duration: DURATION,
               preAllocatedVUs: 50, maxVUs: 400, exec: 'viaGateway', tags: { target: 'gateway' },
               startTime: DURATION },
  },
  // Thresholds on tagged sub-metrics make k6 report them separately in the summary.
  thresholds: {
    'http_req_duration{target:direct}': ['p(50)>=0'],
    'http_req_duration{target:gateway}': ['p(50)>=0'],
    'http_req_failed{target:gateway}': ['rate<0.01'],
  },
  summaryTrendStats: ['avg', 'p(50)', 'p(95)', 'p(99)', 'max'],
};

export function setup() {
  // Fixed, jitter-free backend latency so the difference between the scenarios is the gateway.
  http.post(`${MOCK_URL}/admin/config`, JSON.stringify({ ttft_ms: 20, token_ms: 0, jitter: 0 }),
            { headers: { 'Content-Type': 'application/json' } });
}

const body = (content) => JSON.stringify({ model: 'bench-chat', messages: [{ role: 'user', content }],
                                           max_tokens: 16, temperature: 0.7 });

export function direct() {
  const r = http.post(`${MOCK_URL}/v1/chat/completions`, body(`q ${Math.random()}`),
                      { headers: { 'Content-Type': 'application/json' } });
  check(r, { ok: (x) => x.status === 200 });
}

export function viaGateway() {
  const r = http.post(`${BASE_URL}/v1/chat/completions`, body(`q ${Math.random()}`), { headers });
  check(r, { ok: (x) => x.status === 200 });
}

export const handleSummary = summaryTo('overhead');
