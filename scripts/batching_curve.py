"""Reproducible micro-batching benchmark (no Docker, no k6): batching off vs on across max_wait_ms.

Starts the classifier worker on a local port (fake mode by default: each forward pass costs
FAKE_BASE_MS + FAKE_PER_ITEM_MS x batch size, one pass at a time like a single GPU), then drives it
through the gateway's own ClassifierBackend + MicroBatcher with N closed-loop clients.

    python scripts/batching_curve.py                    # writes results/batching_curve.csv (+ .png)
    python scripts/batching_curve.py --duration 20 --clients 4 64 --waits 1 2 5 10 20

With --worker-url you can point it at a real worker instead (e.g. DistilRoBERTa on a GPU).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import csv
import os
import platform
import socket
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextlib.asynccontextmanager
async def local_worker():
    os.environ.setdefault("WORKER_MODE", "fake")
    import uvicorn

    from classifier.app import create_app

    port = free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(), host="127.0.0.1", port=port, log_level="warning"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await task


async def run_setting(url: str, clients: int, duration: float, wait_ms: float | None) -> dict[str, float]:
    import httpx

    from gateway.backends.classifier import ClassifierBackend
    from gateway.batching.batcher import MicroBatcher
    from gateway.config import BackendConfig

    cfg = BackendConfig(name="classifier", type="classifier", base_url=url, max_concurrency=4)
    backend = ClassifierBackend(
        cfg, httpx.AsyncClient(base_url=url, timeout=60, limits=httpx.Limits(max_connections=clients + 8))
    )
    batcher = MicroBatcher(
        "bench",
        lambda items: backend.classify(items, "m"),
        max_batch_size=32,
        max_wait_ms=wait_ms or 0,
        max_concurrent_batches=2,
        enabled=wait_ms is not None,
    )
    batcher.start()
    latencies: list[float] = []
    deadline = time.perf_counter() + duration
    warmup_until = time.perf_counter() + min(2.0, duration / 5)

    async def client(i: int) -> None:
        n = 0
        while time.perf_counter() < deadline:
            t0 = time.perf_counter()
            await batcher.submit(f"client {i} sentence {n} about the budget vote")
            if t0 >= warmup_until:
                latencies.append(time.perf_counter() - t0)
            n += 1

    await asyncio.gather(*(client(i) for i in range(clients)))
    await batcher.stop()
    await backend.aclose()
    measured = duration - (warmup_until - (deadline - duration))
    lat = sorted(latencies)
    return {
        "throughput_rps": len(lat) / measured,
        "p50_ms": statistics.median(lat) * 1000,
        "p99_ms": lat[int(len(lat) * 0.99) - 1] * 1000,
        "avg_batch": batcher.items / max(1, batcher.batches),
    }


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--duration", type=float, default=10.0, help="seconds per setting")
    ap.add_argument("--clients", type=int, nargs="+", default=[4, 64], help="concurrent clients")
    ap.add_argument("--waits", type=float, nargs="+", default=[1, 2, 5, 10, 20], help="max_wait_ms values")
    ap.add_argument("--worker-url", help="use an already running worker instead of starting one")
    ap.add_argument("--out", default=str(ROOT / "results" / "batching_curve.csv"))
    ap.add_argument("--from-csv", help="only draw the chart from an earlier run's CSV")
    args = ap.parse_args()

    if args.from_csv:
        with open(args.from_csv, newline="", encoding="utf-8") as f:
            saved = [
                {
                    **r,
                    "clients": int(r["clients"]),
                    "throughput_rps": float(r["throughput_rps"]),
                    "p99_ms": float(r["p99_ms"]),
                }
                for r in csv.DictReader(f)
            ]
        plot(saved, Path(args.from_csv).with_suffix(".png"))
        return

    rows = []
    async with contextlib.AsyncExitStack() as stack:
        url = args.worker_url or await stack.enter_async_context(local_worker())
        for clients in args.clients:
            for wait in [None, *args.waits]:
                r = await run_setting(url, clients, args.duration, wait)
                label = "off" if wait is None else f"{wait:g} ms"
                rows.append({"clients": clients, "batching": label, **{k: round(v, 2) for k, v in r.items()}})
                print(
                    f"clients={clients:<3} batching={label:<6} throughput={r['throughput_rps']:8.1f} req/s  "
                    f"p50={r['p50_ms']:7.1f} ms  p99={r['p99_ms']:7.1f} ms  avg batch={r['avg_batch']:.1f}"
                )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out}")
    print(
        f"machine: {platform.platform()}, {platform.processor() or platform.machine()}, "
        f"python {platform.python_version()}"
    )
    if args.worker_url:  # its timing is whatever that worker does; the FAKE_* knobs don't apply
        print(f"worker: external {args.worker_url}")
    else:
        print(
            f"worker: local fake mode (FAKE_BASE_MS={os.environ.get('FAKE_BASE_MS', '20')}, "
            f"FAKE_PER_ITEM_MS={os.environ.get('FAKE_PER_ITEM_MS', '0.6')})"
        )
    plot(rows, out.with_suffix(".png"))


def plot(rows: list[dict], path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(install the 'bench' extra for a PNG chart: uv sync --extra bench)")
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for clients in sorted({r["clients"] for r in rows}):
        sub = [r for r in rows if r["clients"] == clients]
        labels = [r["batching"] for r in sub]
        ax1.plot(labels, [r["throughput_rps"] for r in sub], marker="o", label=f"{clients} clients")
        ax2.plot(labels, [r["p99_ms"] for r in sub], marker="o", label=f"{clients} clients")
    ax1.set(title="Classifier throughput", xlabel="max_wait_ms (off = no batching)", ylabel="requests / s")
    ax2.set(title="p99 latency", xlabel="max_wait_ms (off = no batching)", ylabel="ms")
    ax2.set_yscale("log")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"wrote {path}")


if __name__ == "__main__":
    asyncio.run(main())
