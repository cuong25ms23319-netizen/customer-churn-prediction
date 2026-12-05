"""Status of the automation jobs (retrain, deploy) as small JSON files, exported to Prometheus.

Each job writes `ops/status/<task>.json` when it finishes. `python -m churn.ops_status serve` (the
`ops-exporter` Compose service) reads that folder on every scrape and exposes:

- `churn_ops_last_status{task, detail}`: 1 ok (changed something), 0 no-op, -1 failed/rejected
- `churn_ops_last_run_timestamp_seconds{task}`

Prometheus alerts RetrainFailed and DeployFailed read the first one.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

OK, NOOP, FAILED = 1, 0, -1
TASKS = ("retrain", "deploy")
DETAIL_MAX = 120


def status_dir() -> Path:
    return Path(os.environ.get("OPS_STATUS_DIR", "ops/status"))


def write_status(task: str, status: int, detail: str, extra: dict | None = None) -> Path:
    if task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}")
    if status not in (OK, NOOP, FAILED):
        raise ValueError("status must be 1, 0 or -1")
    out = status_dir()
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{task}.json"
    body = {
        "task": task,
        "status": status,
        "detail": " ".join(str(detail).split())[:DETAIL_MAX],
        "timestamp": time.time(),
        **(extra or {}),
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(body, indent=2) + "\n")
    tmp.replace(path)
    return path


def read_status(task: str, root: Path | None = None) -> dict | None:
    path = (root or status_dir()) / f"{task}.json"
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


class StatusCollector:
    """prometheus_client collector: re-reads the status files on every scrape."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def collect(self):
        from prometheus_client.core import GaugeMetricFamily

        status = GaugeMetricFamily(
            "churn_ops_last_status",
            "Last result of an automation task: 1 ok, 0 no-op, -1 failed or rejected",
            labels=["task", "detail"],
        )
        stamp = GaugeMetricFamily(
            "churn_ops_last_run_timestamp_seconds",
            "Unix time an automation task last finished",
            labels=["task"],
        )
        for task in TASKS:
            body = read_status(task, self.root)
            if body is None:
                continue
            status.add_metric([task, body.get("detail", "")], float(body["status"]))
            stamp.add_metric([task], float(body["timestamp"]))
        yield status
        yield stamp


def serve(port: int, root: Path) -> None:  # pragma: no cover - runs forever
    from prometheus_client import REGISTRY, start_http_server

    REGISTRY.register(StatusCollector(root))
    start_http_server(port)
    print(f"ops-exporter on :{port}, reading {root}", flush=True)
    while True:
        time.sleep(3600)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Automation status files and exporter")
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=9101)
    w = sub.add_parser("write", help="record a task result (used by scripts/deploy_agent.sh)")
    w.add_argument("--task", required=True, choices=TASKS)
    w.add_argument("--status", required=True, type=int, choices=(OK, NOOP, FAILED))
    w.add_argument("--detail", default="")
    args = parser.parse_args(argv)
    if args.cmd == "serve":
        serve(args.port, status_dir())
        return 0
    print(write_status(args.task, args.status, args.detail))
    return 0


if __name__ == "__main__":
    sys.exit(main())
