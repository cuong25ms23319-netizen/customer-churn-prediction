"""Closed-loop load test on POST /predict: 10 clients, 10 s warm-up, 60 s measured.

Writes reports/load_test.md. Exit 1 if p95 >= 100 ms or any 5xx.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import threading
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOCK = threading.Lock()


def worker(base: str, body: dict, stop_at: float, warm_until: float, out: list, codes: Counter):
    with httpx.Client(base_url=base, timeout=10.0) as client:
        while (now := time.perf_counter()) < stop_at:
            try:
                status = client.post("/predict", json=body).status_code
            except httpx.HTTPError:
                status = 0
            elapsed = time.perf_counter() - now
            if now >= warm_until:
                with LOCK:
                    out.append(elapsed)
                    codes[status] += 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=os.environ.get("BASE_URL", "http://localhost:8000"))
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--warmup", type=float, default=10.0)
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--out", type=Path, default=ROOT / "reports/load_test.md")
    args = parser.parse_args(argv)

    body = json.loads((ROOT / "examples/customer.json").read_text())
    latencies: list[float] = []
    codes: Counter = Counter()
    start = time.perf_counter()
    warm_until = start + args.warmup
    stop_at = warm_until + args.duration
    threads = [
        threading.Thread(
            target=worker, args=(args.base_url, body, stop_at, warm_until, latencies, codes)
        )
        for _ in range(args.clients)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    lat = np.asarray(latencies)
    n = len(lat)
    p50, p95, p99 = np.percentile(lat, [50, 95, 99]) if n else (float("nan"),) * 3
    n_5xx = sum(c for s, c in codes.items() if s >= 500 or s == 0)
    passed = n > 0 and p95 < 0.100 and n_5xx == 0
    report = "\n".join(
        [
            "# Load test",
            "",
            f"- Date: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}",
            f"- Target: `POST {args.base_url}/predict`, {args.clients} closed-loop clients, "
            f"{args.warmup:.0f} s warm-up discarded, {args.duration:.0f} s measured",
            f"- Machine: {platform.platform()}, {os.cpu_count()} CPUs",
            "",
            "| requests | RPS | p50 (ms) | p95 (ms) | p99 (ms) | status counts | result |",
            "| --- | --- | --- | --- | --- | --- | --- |",
            f"| {n} | {n / args.duration:.1f} | {p50 * 1000:.1f} | {p95 * 1000:.1f} | "
            f"{p99 * 1000:.1f} | {dict(sorted(codes.items()))} | {'PASS' if passed else 'FAIL'} |",
            "",
            "Pass criteria: p95 < 100 ms and no 5xx (status 0 = connection error).",
            "",
        ]
    )
    print(report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
