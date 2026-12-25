"""TabICL teacher for E07: turns customers into the soft labels the student learns.

`scripts/distill_teacher.py` scores the original training split once (out-of-fold). A retrain
adds customers that file has never seen; `extend_teacher` scores only those, with the customers
that already have a score (and their labels) as TabICL's context. A new customer is never part
of its own context, so the teacher never sees the label it scores.

Needs the `tabicl` package (installed in the Docker image; not needed to serve).
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("churn.teacher")
SEED = 42


def encode(df: pd.DataFrame, schema: dict) -> np.ndarray:
    """Numeric columns as they are, categoricals as their index in the schema (TabICL input)."""
    from churn.features import CATEGORICAL, ENGINEERED, NUMERIC_RAW, to_model_frame

    frame = to_model_frame(df)
    num = frame[NUMERIC_RAW + ENGINEERED].to_numpy(float)
    codes = [
        frame[c].map({v: i for i, v in enumerate(schema["categorical"][c])}).to_numpy(float)
        for c in CATEGORICAL
    ]
    return np.hstack([num, np.stack(codes, 1)])


def tabicl_logits(
    context: pd.DataFrame, rows: pd.DataFrame, schema: dict, threads: int = 4
) -> np.ndarray:
    """TabICL logits for `rows`, given `context` (with labels in column `y`)."""
    import torch
    from tabicl import TabICLClassifier

    torch.set_num_threads(threads)
    # batch_size=1: same scores as the default 8, peak memory about 2.4 GB instead of 7.3 GB
    # (513 customers, 4,930 context rows, measured 2026-12-25); fits the Docker Desktop limit.
    model = TabICLClassifier(device="cpu", random_state=SEED, batch_size=1)
    model.fit(encode(context, schema), context["y"].to_numpy().astype(int))
    p = np.clip(model.predict_proba(encode(rows, schema))[:, 1], 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def extend_teacher(
    teacher: dict,
    train_df: pd.DataFrame,
    schema: dict,
    out_path: Path,
    scorer: Callable[[pd.DataFrame, pd.DataFrame, dict], np.ndarray] = tabicl_logits,
) -> tuple[Path | None, dict]:
    """Score the training customers the teacher file lacks; write the extended file.

    Returns (path of the extended file or None when nothing was missing, numbers for the status).
    """
    known = teacher["logit"]
    ids = train_df["customerID"].astype(str)
    missing = ~ids.isin(set(known))
    n = int(missing.sum())
    if n == 0:
        return None, {"teacher_scored": 0}
    start = time.perf_counter()
    logits = scorer(train_df[~missing], train_df[missing], schema)
    seconds = round(time.perf_counter() - start, 1)
    log.info("teacher scored %d new customers in %.1f s", n, seconds)
    out = dict(teacher)
    out["logit"] = known | {
        i: round(float(v), 5) for i, v in zip(ids[missing], logits, strict=True)
    }
    out["note"] = (
        f"{teacher.get('note', '')}; {n} customers added by a retrain, scored with the "
        f"{int((~missing).sum())} already-scored training customers as context"
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    return out_path, {"teacher_scored": n, "teacher_seconds": seconds}
