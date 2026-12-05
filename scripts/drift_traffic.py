"""Send a batch of /predict traffic that is either like the training data or deliberately shifted.

Demo of drift detection: `--mode drift` turns customers into new, month-to-month, fibre customers
paying more (the kind of shift a pricing change or a new acquisition campaign could cause), which
the FeatureDrift alert should catch; `--mode normal` replays real rows, which should stay stable.

Usage: python scripts/drift_traffic.py --mode drift [--n 600] [--base-url URL] [--seed 0]
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_portfolio import ROOT, load_rows, score  # noqa: E402

INTERNET_FIELDS = (
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)


def shift(body: dict, rng: random.Random) -> dict:
    out = dict(body)
    out["Contract"] = "Month-to-month"
    out["tenure"] = rng.randint(0, 6)
    out["InternetService"] = "Fiber optic"
    for field in INTERNET_FIELDS:  # with an internet service, "No internet service" is invalid
        if out[field] == "No internet service":
            out[field] = "No"
    out["OnlineSecurity"] = out["TechSupport"] = "No"
    out["MonthlyCharges"] = round(min(149.0, max(out["MonthlyCharges"], 70.0) * 1.2), 2)
    out["TotalCharges"] = round(out["MonthlyCharges"] * out["tenure"], 2)
    out["PaymentMethod"] = "Electronic check"
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=["drift", "normal"], required=True)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--csv", type=Path, default=ROOT / "data/raw/telco.csv")
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    rows = rng.sample(load_rows(args.csv), args.n)
    if args.mode == "drift":
        rows = [shift(r, rng) for r in rows]
    statuses, levels, secs = score(rows, args.base_url, args.workers)
    ok = statuses.get(200, 0)
    print(f"{args.mode}: sent {ok}/{len(rows)} in {secs:.1f} s; status {dict(statuses)}")
    print("risk levels: " + ", ".join(f"{k} {v}" for k, v in sorted(levels.items())))
    return 0 if ok == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
