"""Generate deploy/grafana/dashboard.json (run after changing panels; the JSON is committed).

python scripts/make_dashboard.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DS = {"type": "prometheus", "uid": "prometheus"}
OUT = Path(__file__).resolve().parents[1] / "deploy" / "grafana" / "dashboard.json"

_id = 0


def _next_id() -> int:
    global _id
    _id += 1
    return _id


def target(expr: str, legend: str = "", ref: str = "A") -> dict[str, Any]:
    return {"datasource": DS, "expr": expr, "legendFormat": legend, "refId": ref, "range": True}


def stat(
    title: str,
    expr: str,
    unit: str,
    x: int,
    y: int,
    w: int = 4,
    thresholds: list | None = None,
    decimals: int | None = None,
) -> dict[str, Any]:
    steps = thresholds or [{"color": "green", "value": None}]
    defaults: dict[str, Any] = {
        "unit": unit,
        "thresholds": {"mode": "absolute", "steps": steps},
        "color": {"mode": "thresholds"},
    }
    if decimals is not None:
        defaults["decimals"] = decimals
    return {
        "id": _next_id(),
        "type": "stat",
        "title": title,
        "datasource": DS,
        "gridPos": {"h": 4, "w": w, "x": x, "y": y},
        "targets": [target(expr)],
        "fieldConfig": {"defaults": defaults, "overrides": []},
        "options": {
            "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
            "colorMode": "value",
            "graphMode": "area",
            "textMode": "auto",
        },
    }


def ts(
    title: str,
    targets: list[dict[str, Any]],
    unit: str,
    x: int,
    y: int,
    w: int = 12,
    h: int = 8,
    stack: bool = False,
    description: str = "",
) -> dict[str, Any]:
    for i, t in enumerate(targets):
        t["refId"] = chr(ord("A") + i)
    return {
        "id": _next_id(),
        "type": "timeseries",
        "title": title,
        "description": description,
        "datasource": DS,
        "gridPos": {"h": h, "w": w, "x": x, "y": y},
        "targets": targets,
        "fieldConfig": {
            "defaults": {
                "unit": unit,
                "custom": {
                    "drawStyle": "line",
                    "lineWidth": 1,
                    "fillOpacity": 10 if not stack else 40,
                    "showPoints": "never",
                    "stacking": {"mode": "normal" if stack else "none"},
                },
            },
            "overrides": [],
        },
        "options": {
            "legend": {"displayMode": "list", "placement": "bottom"},
            "tooltip": {"mode": "multi", "sort": "desc"},
        },
    }


def row(title: str, y: int) -> dict[str, Any]:
    return {
        "id": _next_id(),
        "type": "row",
        "title": title,
        "collapsed": False,
        "gridPos": {"h": 1, "w": 24, "x": 0, "y": y},
        "panels": [],
    }


def q(hist: str, quantile: float, by: str, where: str = "") -> str:
    sel = f"{{{where}}}" if where else ""
    return f"histogram_quantile({quantile}, sum by (le, {by}) (rate({hist}_bucket{sel}[$__rate_interval])))"


RATE = "$__rate_interval"
NOT_CACHED = 'cache!~"exact|semantic"'

panels: list[dict[str, Any]] = [
    row("Overview", 0),
    stat("Requests / s", f"sum(rate(gateway_requests_total[{RATE}]))", "reqps", 0, 1),
    stat(
        "Error rate",
        f'sum(rate(gateway_requests_total{{status=~"5.."}}[{RATE}])) / '
        f"clamp_min(sum(rate(gateway_requests_total[{RATE}])), 1e-9)",
        "percentunit",
        4,
        1,
        thresholds=[
            {"color": "green", "value": None},
            {"color": "orange", "value": 0.01},
            {"color": "red", "value": 0.05},
        ],
        decimals=2,
    ),
    stat(
        "p50 latency (uncached)",
        q("gateway_request_latency_seconds", 0.5, "x", NOT_CACHED).replace(", x", ""),
        "s",
        8,
        1,
    ),
    stat(
        "p99 latency (uncached)",
        q("gateway_request_latency_seconds", 0.99, "x", NOT_CACHED).replace(", x", ""),
        "s",
        12,
        1,
    ),
    stat(
        "Cache hit ratio",
        f'sum(rate(gateway_cache_lookups_total{{layer="exact",result="hit"}}[{RATE}]) + '
        f'rate(gateway_cache_lookups_total{{layer="semantic",result="hit"}}[{RATE}])) / '
        f'clamp_min(sum(rate(gateway_cache_lookups_total{{layer="exact"}}[{RATE}])), 1e-9)',
        "percentunit",
        16,
        1,
        decimals=1,
    ),
    stat(
        "USD saved by cache (range)",
        "sum(increase(gateway_cache_saved_usd_total[$__range]))",
        "currencyUSD",
        20,
        1,
        decimals=4,
    ),
    row("Traffic and latency", 5),
    ts(
        "Requests / s by model and status",
        [target(f"sum by (model, status) (rate(gateway_requests_total[{RATE}]))", "{{model}} {{status}}")],
        "reqps",
        0,
        6,
    ),
    ts(
        "Latency by model (uncached)",
        [
            target(q("gateway_request_latency_seconds", 0.5, "model", NOT_CACHED), "p50 {{model}}"),
            target(q("gateway_request_latency_seconds", 0.95, "model", NOT_CACHED), "p95 {{model}}"),
            target(q("gateway_request_latency_seconds", 0.99, "model", NOT_CACHED), "p99 {{model}}"),
        ],
        "s",
        12,
        6,
    ),
    ts(
        "Time to first token by backend",
        [
            target(q("gateway_ttft_seconds", 0.5, "backend"), "p50 {{backend}}"),
            target(q("gateway_ttft_seconds", 0.95, "backend"), "p95 {{backend}}"),
        ],
        "s",
        0,
        14,
    ),
    ts(
        "Decode speed (tokens / s per stream, median)",
        [target(q("gateway_stream_tokens_per_second", 0.5, "backend"), "{{backend}}")],
        "none",
        12,
        14,
    ),
    ts(
        "Token throughput",
        [target(f"sum by (backend, type) (rate(gateway_tokens_total[{RATE}]))", "{{backend}} {{type}}")],
        "none",
        0,
        22,
        stack=True,
    ),
    ts(
        "Upstream spend (USD / hour)",
        [target(f"sum by (backend) (rate(gateway_cost_usd_total[{RATE}])) * 3600", "{{backend}}")],
        "currencyUSD",
        12,
        22,
    ),
    row("Cache", 30),
    ts(
        "Cache lookups / s",
        [target(f"sum by (layer, result) (rate(gateway_cache_lookups_total[{RATE}]))", "{{layer}} {{result}}")],
        "reqps",
        0,
        31,
        w=8,
    ),
    ts(
        "Latency: cache hit vs miss (p50)",
        [
            target(q("gateway_cache_hit_latency_seconds", 0.5, "layer"), "hit {{layer}}"),
            target(
                q("gateway_request_latency_seconds", 0.5, "x", 'route="chat",cache="miss"').replace(", x", ""), "miss"
            ),
        ],
        "s",
        8,
        31,
        w=8,
    ),
    ts(
        "USD saved / hour",
        [target(f"sum by (layer) (rate(gateway_cache_saved_usd_total[{RATE}])) * 3600", "{{layer}}")],
        "currencyUSD",
        16,
        31,
        w=8,
    ),
    row("Micro-batching", 39),
    ts(
        "Batch size",
        [
            target(
                f"sum by (batcher) (rate(gateway_batch_size_sum[{RATE}])) / "
                f"clamp_min(sum by (batcher) (rate(gateway_batch_size_count[{RATE}])), 1e-9)",
                "avg {{batcher}}",
            ),
            target(q("gateway_batch_size", 0.95, "batcher"), "p95 {{batcher}}"),
        ],
        "none",
        0,
        40,
        w=8,
    ),
    ts(
        "Queue wait before dispatch",
        [
            target(q("gateway_batch_queue_wait_seconds", 0.5, "batcher"), "p50 {{batcher}}"),
            target(q("gateway_batch_queue_wait_seconds", 0.99, "batcher"), "p99 {{batcher}}"),
        ],
        "s",
        8,
        40,
        w=8,
    ),
    ts(
        "Batches / s and queue depth",
        [
            target(f"sum by (batcher) (rate(gateway_batch_size_count[{RATE}]))", "batches/s {{batcher}}"),
            target("sum by (batcher) (gateway_batch_queue_depth)", "queued {{batcher}}"),
        ],
        "none",
        16,
        40,
        w=8,
    ),
    row("Reliability", 48),
    ts(
        "Circuit breaker state (0 closed, 1 half-open, 2 open)",
        [target("max by (backend) (gateway_circuit_breaker_state)", "{{backend}}")],
        "none",
        0,
        49,
        w=8,
    ),
    ts(
        "Backend healthy (min over replicas)",
        [target("min by (backend) (gateway_backend_healthy)", "{{backend}}")],
        "none",
        8,
        49,
        w=8,
    ),
    ts(
        "In flight per backend (sum over replicas)",
        [target("sum by (backend) (gateway_backend_inflight)", "{{backend}}")],
        "none",
        16,
        49,
        w=8,
    ),
    ts(
        "Upstream errors / s by kind",
        [target(f"sum by (backend, kind) (rate(gateway_upstream_errors_total[{RATE}]))", "{{backend}} {{kind}}")],
        "reqps",
        0,
        57,
        w=8,
    ),
    ts(
        "Retries and failovers / s",
        [
            target(f"sum by (model) (rate(gateway_retries_total[{RATE}]))", "retries {{model}}"),
            target(f"sum by (model) (rate(gateway_failovers_total[{RATE}]))", "failovers {{model}}"),
        ],
        "reqps",
        8,
        57,
        w=8,
    ),
    ts(
        "Rate-limit rejections / s",
        [target(f"sum by (limit) (rate(gateway_ratelimit_rejections_total[{RATE}]))", "{{limit}}")],
        "reqps",
        16,
        57,
        w=8,
    ),
    ts(
        "In-flight requests per replica",
        [target("gateway_inflight_requests", "{{instance}}")],
        "none",
        0,
        65,
        w=24,
        h=6,
    ),
]

dashboard = {
    "uid": "llm-gateway",
    "title": "LLM Gateway",
    "tags": ["llm", "gateway"],
    "timezone": "browser",
    "schemaVersion": 39,
    "version": 1,
    "refresh": "5s",
    "time": {"from": "now-15m", "to": "now"},
    "templating": {"list": []},
    "annotations": {"list": []},
    "panels": panels,
}

if __name__ == "__main__":
    OUT.write_text(json.dumps(dashboard, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(panels)} panels)")
