// CI smoke test: a little of everything, fails the build on any error.
import http from 'k6/http';
import { check } from 'k6';
import { BASE_URL, headers, chat, summaryTo } from './lib/common.js';

export const options = {
  vus: 5,
  duration: '20s',
  thresholds: { checks: ['rate==1.0'], http_req_failed: ['rate==0'] },
};

export default function () {
  chat(`smoke ${__VU}-${__ITER}`, { temperature: 0.7 });
  chat('cached smoke prompt', { temperature: 0 });
  const s = http.post(`${BASE_URL}/v1/chat/completions`, JSON.stringify({
    model: 'mock-chat', stream: true, max_tokens: 16, messages: [{ role: 'user', content: 'stream' }],
  }), { headers });
  check(s, { 'stream ok': (r) => r.status === 200 && r.body.includes('[DONE]') });
  const c = http.post(`${BASE_URL}/v1/classify`, JSON.stringify({ model: 'inclination', input: `text ${__ITER}` }), { headers });
  check(c, { 'classify ok': (r) => r.status === 200 });
  const e = http.post(`${BASE_URL}/v1/embeddings`, JSON.stringify({ model: 'embed-small', input: 'hello' }), { headers });
  check(e, { 'embeddings ok': (r) => r.status === 200 });
}

export const handleSummary = summaryTo('smoke');
