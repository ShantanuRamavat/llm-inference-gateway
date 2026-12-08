// Shared helpers for the k6 scripts. Configure with env vars:
//   BASE_URL (default http://localhost:8080), API_KEY, ADMIN_TOKEN, MODEL
import http from 'k6/http';
import { check } from 'k6';

export const BASE_URL = __ENV.BASE_URL || 'http://localhost:8080';
export const API_KEY = __ENV.API_KEY || 'gw-dev-key-change-me';
export const ADMIN_TOKEN = __ENV.ADMIN_TOKEN || 'change-me-admin-token';
export const MODEL = __ENV.MODEL || 'mock-chat';

export const headers = {
  'Content-Type': 'application/json',
  Authorization: `Bearer ${API_KEY}`,
};

export function chat(content, extra = {}, tags = {}) {
  const body = JSON.stringify({
    model: extra.model || MODEL,
    messages: [{ role: 'user', content }],
    max_tokens: 32,
    ...extra,
  });
  const res = http.post(`${BASE_URL}/v1/chat/completions`, body, { headers, tags });
  check(res, { 'status 200': (r) => r.status === 200 });
  return res;
}

export function admin(method, path, body) {
  return http.request(method, `${BASE_URL}${path}`, body ? JSON.stringify(body) : null, {
    headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${ADMIN_TOKEN}` },
  });
}

// Write the end-of-test summary as JSON next to the human-readable one, for BENCHMARKS.md.
export function summaryTo(name) {
  return (data) => ({
    stdout: textSummary(data),
    [`results/${name}.json`]: JSON.stringify(data, null, 2),
  });
}

function textSummary(data) {
  const m = data.metrics;
  const lines = [];
  for (const key of Object.keys(m).sort()) {
    const v = m[key].values;
    if (v['p(50)'] !== undefined) {
      lines.push(`${key}: p50=${v['p(50)'].toFixed(2)} p95=${v['p(95)'].toFixed(2)} p99=${(v['p(99)'] ?? NaN).toFixed(2)} avg=${v.avg.toFixed(2)}`);
    } else if (v.rate !== undefined) {
      lines.push(`${key}: rate=${v.rate.toFixed(4)}${v.count !== undefined ? ` count=${v.count}` : ''}`);
    } else if (v.count !== undefined) {
      lines.push(`${key}: count=${v.count}`);
    }
  }
  return lines.join('\n') + '\n';
}
