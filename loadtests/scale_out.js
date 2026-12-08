// Benchmark 5: scale-out. Run against the nginx load balancer with 1 and then 3 gateway replicas
// (docker compose up -d --scale gateway=3). One API key limited to LIMIT_RPM requests/minute is driven
// at 3x that rate. Whatever the replica count, admitted requests must stay within the budget:
//   allowed <= LIMIT_RPM (initial full bucket) + LIMIT_RPM * minutes
import { Counter } from 'k6/metrics';
import http from 'k6/http';
import { BASE_URL, admin, summaryTo } from './lib/common.js';

const LIMIT_RPM = Number(__ENV.LIMIT_RPM || 600);
const DURATION_S = Number(__ENV.DURATION_S || 60);
const allowed = new Counter('admitted');
const limited = new Counter('rate_limited');

export const options = {
  scenarios: {
    hammer: { executor: 'constant-arrival-rate', rate: Math.ceil((LIMIT_RPM * 3) / 60), timeUnit: '1s',
              duration: `${DURATION_S}s`, preAllocatedVUs: 50, maxVUs: 300 },
  },
  thresholds: {
    // The point of the test: the shared Redis bucket holds across replicas.
    admitted: [`count<=${LIMIT_RPM + Math.ceil((LIMIT_RPM * DURATION_S) / 60) + 5}`],
  },
};

export function setup() {
  const r = admin('POST', '/admin/keys', { name: `scale-out-${Date.now()}`, requests_per_minute: LIMIT_RPM,
                                          tokens_per_minute: 100000000 });
  return { key: r.json('key') };
}

export default function (data) {
  const res = http.post(`${BASE_URL}/v1/chat/completions`, JSON.stringify({
    model: 'mock-chat', max_tokens: 8, temperature: 0.7, messages: [{ role: 'user', content: `${Math.random()}` }],
  }), { headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${data.key}` } });
  if (res.status === 200) allowed.add(1);
  else if (res.status === 429) limited.add(1);
}

export const handleSummary = summaryTo('scale-out');
