"""Write a demo "new customers" file into data/incoming/ for the retrain job.

The IBM data is a fixed snapshot, so there is no real new data. This copies rows of the TRAINING
split under new customer IDs (and, with --shift, as the drifted customers of drift_traffic.py).
Only training rows are used: copying validation or test rows would leak the locked test set into
training. A real deployment drops the month's billing extract here instead.

Usage: python scripts/make_incoming_sample.py [--n 700] [--seed 7] [--name customers_demo.csv]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", type=Path, default=ROOT / "data/raw/telco.csv")
    ap.add_argument("--split", type=Path, default=ROOT / "splits/split_v1.json")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data/incoming")
    ap.add_argument("--name", default="customers_demo.csv")
    ap.add_argument("--n", type=int, default=700)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)

    df = pd.read_csv(args.csv, dtype=str, keep_default_na=False)
    train_ids = set(json.loads(args.split.read_text())["train"])
    pool = df[df["customerID"].isin(train_ids)]
    new = pool.sample(min(args.n, len(pool)), random_state=args.seed).copy()
    new["customerID"] = [f"NEW-{args.seed}-{i:05d}" for i in range(len(new))]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / args.name
    new.to_csv(out, index=False)
    print(f"wrote {len(new)} rows (from the training split only) to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
