"""Error rate per second and recovery time from a k6 CSV run of loadtests/failover.js.

k6 run --out csv=results/failover.csv loadtests/failover.js
python scripts/analyze_failover.py results/failover.csv
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict


def main(path: str) -> None:
    per_second: dict[int, list[int]] = defaultdict(lambda: [0, 0])  # second -> [requests, failures]
    start = None
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["metric_name"] != "http_req_failed" or row.get("scenario") != "traffic":
                continue
            t = int(float(row["timestamp"]))
            start = t if start is None else min(start, t)
            bucket = per_second[t]
            bucket[0] += 1
            bucket[1] += int(float(row["metric_value"]))
    if start is None:
        sys.exit("no traffic rows found")
    total = sum(b[0] for b in per_second.values())
    failed = sum(b[1] for b in per_second.values())
    print(f"requests={total} failed={failed} error_rate={failed / total:.4%}")
    failing = sorted(t - start for t, b in per_second.items() if b[1])
    if failing:
        print(
            f"errors between t={failing[0]}s and t={failing[-1]}s "
            f"(outage injected at t=30s) -> recovery took {max(0, failing[-1] - 30)}s after the outage began"
        )
    print("second,requests,failures")
    for t in sorted(per_second):
        r, f = per_second[t]
        print(f"{t - start},{r},{f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/failover.csv")
