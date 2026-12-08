-- Atomic two-bucket token-bucket check for one API key (requests/min and tokens/min).
--
-- KEYS[1] request bucket hash, KEYS[2] token bucket hash
-- ARGV[1] request capacity        ARGV[2] request refill per ms
-- ARGV[3] token capacity          ARGV[4] token refill per ms
-- ARGV[5] requests to take        ARGV[6] tokens to take
-- ARGV[7] mode: "take" (check both, take from both only if both allow)
--               "charge" (take tokens unconditionally; the bucket may go negative, i.e. into debt)
--
-- Returns {allowed (0/1), retry_after_ms, requests_left, tokens_left, limited_by}
-- limited_by is "" when allowed, otherwise "requests" or "tokens".
--
-- Redis runs a script to completion before serving any other command, so the read-refill-write
-- below cannot interleave with another replica's: that is what makes the limit hold across replicas.
-- The clock comes from the Redis server (TIME), so replicas with skewed clocks still agree.

local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)

local function load(key, capacity, rate)
  local d = redis.call('HMGET', key, 'tokens', 'ts')
  local tokens = tonumber(d[1])
  local ts = tonumber(d[2])
  if tokens == nil or ts == nil then
    return capacity
  end
  local elapsed = math.max(0, now - ts)
  return math.min(capacity, tokens + elapsed * rate)
end

local function save(key, tokens, capacity, rate)
  redis.call('HSET', key, 'tokens', tokens, 'ts', now)
  -- Expire once the bucket would be full again anyway; an absent bucket reads as full.
  local ttl = math.ceil((capacity - math.min(tokens, capacity)) / rate) + 1000
  redis.call('PEXPIRE', key, ttl)
end

local req_cap = tonumber(ARGV[1])
local req_rate = tonumber(ARGV[2])
local tok_cap = tonumber(ARGV[3])
local tok_rate = tonumber(ARGV[4])
local req_cost = tonumber(ARGV[5])
local tok_cost = tonumber(ARGV[6])
local mode = ARGV[7]

local req = load(KEYS[1], req_cap, req_rate)
local tok = load(KEYS[2], tok_cap, tok_rate)

if mode == 'charge' then
  -- Settle tokens that were only known after the response (completion tokens). Debt is floored at
  -- -capacity so one huge response blocks the key for at most about two windows.
  tok = math.max(-tok_cap, tok - tok_cost)
  save(KEYS[2], tok, tok_cap, tok_rate)
  return {1, 0, math.floor(req), math.floor(tok), ''}
end

-- A single request larger than the whole bucket could never pass; let it through on a full bucket.
local tok_need = math.min(tok_cost, tok_cap)

local retry_ms = 0
local limited_by = ''
if req < req_cost then
  retry_ms = math.max(retry_ms, math.ceil((req_cost - req) / req_rate))
  limited_by = 'requests'
end
if tok < tok_need then
  local wait = math.ceil((tok_need - tok) / tok_rate)
  if wait > retry_ms then
    limited_by = 'tokens'
  end
  retry_ms = math.max(retry_ms, wait)
end

if limited_by ~= '' then
  return {0, retry_ms, math.floor(req), math.floor(tok), limited_by}
end

req = req - req_cost
tok = tok - tok_need
save(KEYS[1], req, req_cap, req_rate)
save(KEYS[2], tok, tok_cap, tok_rate)
return {1, 0, math.floor(req), math.floor(tok), ''}
