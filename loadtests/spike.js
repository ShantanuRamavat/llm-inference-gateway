// Spike: 10 -> 300 req/s in 10 s, hold, drop. Watch the HPA, queueing and p99 in Grafana.
import { chat, summaryTo } from './lib/common.js';

export const options = {
  scenarios: {
    spike: {
      executor: 'ramping-arrival-rate', startRate: 10, timeUnit: '1s', preAllocatedVUs: 100, maxVUs: 2000,
      stages: [
        { target: 10, duration: '30s' },
        { target: Number(__ENV.PEAK || 300), duration: '10s' },
        { target: Number(__ENV.PEAK || 300), duration: '1m' },
        { target: 10, duration: '10s' },
        { target: 10, duration: '30s' },
      ],
    },
  },
  thresholds: { http_req_failed: ['rate<0.02'] },
};

export default function () {
  chat(`spike ${Math.random()}`, { temperature: 0.7 });
}

export const handleSummary = summaryTo('spike');
