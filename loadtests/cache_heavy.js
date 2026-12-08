// Benchmark 3: replayed traffic. A pool of popular prompts is asked again and again, some as
// near-duplicates (case, punctuation, filler words), plus a share of one-off prompts.
// Reports hit rate per cache layer and latency for hits versus misses.
import { Counter, Trend } from 'k6/metrics';
import { chat, summaryTo } from './lib/common.js';

const POPULAR = [
  'What is the capital of France?', 'Explain what a token bucket rate limiter is.',
  'How does a circuit breaker work in microservices?', 'Summarize the plot of Hamlet in two sentences.',
  'What is the difference between TCP and UDP?', 'Give three tips for writing clean Python code.',
  'What does HTTP status 429 mean?', 'Explain cosine similarity simply.',
  'What is Kubernetes used for?', 'How do I reverse a list in Python?',
];
// One-off prompts are real, distinct questions (template x two topics). An earlier version used
// "One-off question number <random>", which a real sentence encoder (MiniLM) scores at ~0.93-0.99
// against each other: the semantic cache then "hit" on unrelated prompts and inflated its numbers.
const TEMPLATES = [
  'How does {a} affect {b}?', 'Compare {a} and {b} in a short table.', 'Write a limerick about {a} and {b}.',
  'What do {a} and {b} have in common?', 'Explain {a} to someone who only knows about {b}.',
  'Give me a weekend project that combines {a} with {b}.', 'What is the history of {a} in {b}?',
  'Draft an email inviting a friend to talk about {a} and {b}.',
];
const TOPICS = [
  'volcanoes', 'jazz', 'compound interest', 'sourdough bread', 'black holes', 'chess openings', 'beekeeping',
  'the Roman Empire', 'solar panels', 'marathon training', 'origami', 'quantum computing', 'coral reefs',
  'medieval castles', 'electric cars', 'photosynthesis', 'stand-up comedy', 'the stock market', 'glaciers',
  'video game design', 'ancient Egypt', 'vaccines', 'urban gardening', 'cryptography', 'opera', 'wolves',
  'the printing press', 'skateboarding', 'climate policy', 'tea ceremonies', 'submarines', 'impressionism',
  'machine learning', 'desert ecosystems', 'the Olympics', 'birdwatching', 'nuclear fusion', 'knitting',
  'supply chains', 'the Silk Road', 'meditation', 'robotics', 'rainforests', 'cartography', 'hip hop',
  'antibiotics', 'lighthouses', 'public libraries', 'mountaineering', 'board games',
];
const pick = (xs) => xs[Math.floor(Math.random() * xs.length)];
function oneOff() {
  let a = pick(TOPICS);
  let b = pick(TOPICS);
  while (b === a) b = pick(TOPICS);
  // Fixed order per pair: MiniLM scores "How does A affect B?" vs "How does B affect A?" at ~0.99,
  // a known blind spot of embedding caches (see BENCHMARKS.md), so never send both.
  if (a > b) [a, b] = [b, a];
  return pick(TEMPLATES).replace('{a}', a).replace('{b}', b);
}

const UNIQUE_SHARE = Number(__ENV.UNIQUE_SHARE || 0.2);
const NEAR_DUP_SHARE = Number(__ENV.NEAR_DUP_SHARE || 0.3);

const lookups = new Counter('cache_results');
const hitLatency = new Trend('latency_hit', true);
const missLatency = new Trend('latency_miss', true);
const exactLatency = new Trend('latency_exact', true);
const semanticLatency = new Trend('latency_semantic', true);

export const options = {
  scenarios: {
    replay: { executor: 'constant-arrival-rate', rate: Number(__ENV.RATE || 50), timeUnit: '1s',
              duration: __ENV.DURATION || '2m', preAllocatedVUs: 50, maxVUs: 300 },
  },
  thresholds: {
    'cache_results{layer:exact}': ['count>=0'], 'cache_results{layer:semantic}': ['count>=0'],
    'cache_results{layer:miss}': ['count>=0'],
  },
  summaryTrendStats: ['avg', 'p(50)', 'p(95)', 'p(99)'],
};

function nearDuplicate(p) {
  const variants = [
    (s) => s.toLowerCase(), (s) => s.replace(/[?.]$/, ''), (s) => `${s} `, (s) => s.replace('What', 'what'),
    (s) => s.replace(/\?$/, '??'),
  ];
  return variants[Math.floor(Math.random() * variants.length)](p);
}

export default function () {
  const r = Math.random();
  let prompt;
  if (r < UNIQUE_SHARE) prompt = oneOff();
  else {
    const base = POPULAR[Math.floor(Math.random() * POPULAR.length)];
    prompt = r < UNIQUE_SHARE + NEAR_DUP_SHARE ? nearDuplicate(base) : base;
  }
  const res = chat(prompt, { temperature: 0 });
  const layer = res.headers['X-Gateway-Cache'] || 'unknown';
  lookups.add(1, { layer });
  (layer === 'exact' || layer === 'semantic' ? hitLatency : missLatency).add(res.timings.duration);
  if (layer === 'exact') exactLatency.add(res.timings.duration);
  if (layer === 'semantic') semanticLatency.add(res.timings.duration);
}

export const handleSummary = summaryTo('cache-heavy');
