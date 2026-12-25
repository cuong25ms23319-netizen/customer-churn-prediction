"""Latency of the teacher (TabICL) and the student (bundle v5), one customer per call.

Scores validation customers one at a time, as the API does; the test split is never loaded.
The teacher keeps all 4,930 training customers as its context, as when it made the soft labels.

    OMP_NUM_THREADS=1 .venv/bin/python scripts/teacher_latency.py student 1 200
    OMP_NUM_THREADS=1 <tabicl venv>/python scripts/teacher_latency.py teacher 1 30   # ~20 min
    OMP_NUM_THREADS=4 <tabicl venv>/python scripts/teacher_latency.py teacher 4 10

The tabicl venv is the one in scripts/distill_teacher.py, plus xgboost. Prints one JSON line;
progress goes to stderr. Results: reports/teacher_latency.md.
"""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch  # before scikit-learn: the other order can crash on macOS (two OpenMP runtimes)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
WARMUP = 2


def percentiles(seconds: list[float]) -> dict:
    ms = np.array(seconds) * 1000
    return {
        "p50_ms": round(float(np.percentile(ms, 50)), 2),
        "p95_ms": round(float(np.percentile(ms, 95)), 2),
        "mean_ms": round(float(ms.mean()), 2),
    }


def teacher_predictor(train):
    """TabICL with the whole training split as context (default checkpoint and settings)."""
    from tabicl import TabICLClassifier

    from churn.config import load_schema
    from churn.features import CATEGORICAL, ENGINEERED, NUMERIC_RAW, to_model_frame

    schema = load_schema(REPO / "configs/schema.yaml")

    def encode(part):
        frame = to_model_frame(part)
        num = frame[NUMERIC_RAW + ENGINEERED].to_numpy(float)
        codes = [
            frame[c].map({v: i for i, v in enumerate(schema["categorical"][c])}).to_numpy(float)
            for c in CATEGORICAL
        ]
        return np.hstack([num, np.stack(codes, 1)])

    y = train["y"].to_numpy().astype(int)
    model = TabICLClassifier(device="cpu", random_state=42).fit(encode(train), y)

    def predict(part):
        return model.predict_proba(encode(part))[:, 1]

    return predict


def student_predictor():
    """The served bundle: preprocessing, 5 MLP-PLR students, Platt calibration."""
    from churn.bundle import load_bundle, predict_proba

    bundle = load_bundle(REPO / "models/v5")

    def predict(part):
        return predict_proba(bundle, part)

    return predict


def main() -> None:
    role, threads = sys.argv[1], int(sys.argv[2])
    n_requests = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    torch.set_num_threads(threads)

    from churn.config import load_config
    from churn.data import clean, load_raw, load_split

    cfg = load_config(REPO / "configs/train.yaml")
    df = clean(load_raw(REPO / cfg["data"]["csv"]))
    train, val, _test = load_split(df, REPO / cfg["split"]["path"])  # test is not used

    start = time.perf_counter()
    predict = teacher_predictor(train) if role == "teacher" else student_predictor()
    setup_s = time.perf_counter() - start

    rows = val.sample(n_requests + WARMUP, random_state=0)
    latencies = []
    for i in range(len(rows)):
        start = time.perf_counter()
        predict(rows.iloc[[i]])
        elapsed = time.perf_counter() - start
        if i >= WARMUP:
            latencies.append(elapsed)
        print(f"request {i}: {elapsed * 1000:.0f} ms", file=sys.stderr, flush=True)

    batch = val if role == "student" else val.iloc[:200]
    start = time.perf_counter()
    predict(batch)
    batch_s = time.perf_counter() - start

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mb = peak / 1e6 if sys.platform == "darwin" else peak / 1e3  # bytes on macOS, KiB on Linux
    out = {
        "role": role,
        "threads": threads,
        "setup_s": round(setup_s, 2),
        "single_row": percentiles(latencies),
        "n_requests": n_requests,
        "batch_ms_per_row": round(batch_s * 1000 / len(batch), 3),
        "batch_rows": len(batch),
        "peak_rss_mb": round(peak_mb, 1),
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
