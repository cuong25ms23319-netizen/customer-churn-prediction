"""Score the whole customer list through the running API (the executive dashboard's data source).

Each customer is sent to POST /predict once; the API counts the results into the business metrics
that the "Churn - Executive" Grafana dashboard reads. customerID, gender and SeniorCitizen are never
sent. Run it once per reporting period (e.g. daily) so the dashboard's "last 24 h" view is a
snapshot of the portfolio.

Usage: python scripts/score_portfolio.py [--csv data/raw/telco.csv] [--base-url URL] [--workers 4]
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
CATEGORICAL = (
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
)


def to_request(row: dict) -> dict:
    """CSV row -> the 17-field /predict body. Blank TotalCharges means a new customer (0)."""
    body = {k: row[k] for k in CATEGORICAL}
    body["tenure"] = int(row["tenure"])
    body["MonthlyCharges"] = float(row["MonthlyCharges"])
    total = row["TotalCharges"].strip()
    body["TotalCharges"] = float(total) if total else 0.0
    return body


def load_rows(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return [to_request(r) for r in csv.DictReader(f)]


def score(rows: list[dict], base_url: str, workers: int) -> tuple[Counter, Counter, float]:
    statuses: Counter = Counter()
    levels: Counter = Counter()

    def one(chunk: list[dict]) -> None:
        with httpx.Client(base_url=base_url, timeout=10.0) as client:
            for body in chunk:
                try:
                    r = client.post("/predict", json=body)
                except httpx.HTTPError:
                    statuses["error"] += 1
                    continue
                statuses[r.status_code] += 1
                if r.status_code == 200:
                    levels[r.json()["risk_level"]] += 1

    start = time.perf_counter()
    chunks = [rows[i::workers] for i in range(workers)]
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, chunks))
    return statuses, levels, time.perf_counter() - start


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", type=Path, default=ROOT / "data/raw/telco.csv")
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)

    rows = load_rows(args.csv)
    statuses, levels, secs = score(rows, args.base_url, args.workers)
    ok = statuses.get(200, 0)
    print(f"scored {ok}/{len(rows)} customers in {secs:.1f} s; status {dict(statuses)}")
    print("risk levels: " + ", ".join(f"{k} {v}" for k, v in sorted(levels.items())))
    return 0 if ok == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
