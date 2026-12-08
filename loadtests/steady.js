// Steady mixed load: 70% non-streaming, 30% streaming chat at a fixed arrival rate.
import http from 'k6/http';
import { check } from 'k6';
import { BASE_URL, MODEL, headers, chat, summaryTo } from './lib/common.js';

const RATE = Number(__ENV.RATE || 50);

export const options = {
  scenarios: {
    steady: { executor: 'constant-arrival-rate', rate: RATE, timeUnit: '1s', duration: __ENV.DURATION || '2m',
              preAllocatedVUs: 50, maxVUs: 500 },
  },
  thresholds: { http_req_failed: ['rate<0.01'] },
};

export default function () {
  if (Math.random() < 0.3) {
    const r = http.post(`${BASE_URL}/v1/chat/completions`, JSON.stringify({
      model: MODEL, stream: true, max_tokens: 32, messages: [{ role: 'user', content: `stream ${Math.random()}` }],
    }), { headers, tags: { kind: 'stream' } });
    check(r, { 'stream ok': (x) => x.status === 200 });
  } else {
    chat(`question ${Math.random()}`, { temperature: 0.7 }, { kind: 'plain' });
  }
}

export const handleSummary = summaryTo('steady');
