// Benchmark 4: failover. Steady traffic on mock-chat (mock-a + mock-b); 30 s in, mock-a goes down for
// 30 s (its outage endpoint), then recovers. Run with --out csv=results/failover.csv and use
// scripts/analyze_failover.py for the error rate over time and the recovery time.
// For a harder kill: `docker compose -f deploy/docker-compose.yml kill mock-backend-a` during the run.
import http from 'k6/http';
import { check } from 'k6';
import { chat, summaryTo } from './lib/common.js';

const MOCK_A = __ENV.MOCK_A_URL || 'http://localhost:9001';

export const options = {
  scenarios: {
    traffic: { executor: 'constant-arrival-rate', rate: Number(__ENV.RATE || 50), timeUnit: '1s',
               duration: '90s', preAllocatedVUs: 50, maxVUs: 400, exec: 'traffic' },
    chaos: { executor: 'shared-iterations', vus: 1, iterations: 1, startTime: '30s', exec: 'outage' },
  },
  thresholds: { 'http_req_failed{scenario:traffic}': ['rate<0.05'] },
};

export function traffic() {
  chat(`failover ${Math.random()}`, { temperature: 0.7, model: 'mock-chat' });
}

export function outage() {
  const r = http.post(`${MOCK_A}/admin/outage`, JSON.stringify({ seconds: 30 }),
                      { headers: { 'Content-Type': 'application/json' } });
  check(r, { 'outage started': (x) => x.status === 200 });
}

export const handleSummary = summaryTo('failover');
