"""Teacher for E07: out-of-fold TabICL scores for the training split (soft labels).

TabICL (Qu et al., ICML 2025; BSD-3-Clause, pretrained tabular transformer, in-context learning)
is too slow to serve on CPU, so it only teaches: the MLP-PLR student in `churn.train` (E07)
learns these scores instead of the 0/1 labels. Scores are out-of-fold (5 folds inside the train
split), so no customer is scored by a teacher that saw its own label. Validation and test rows
are never given to the teacher.

Needs `tabicl`, which the serving image and requirements.txt do not install:

    uv venv /tmp/fm && uv pip install -p /tmp/fm/bin/python tabicl pandas pyyaml scikit-learn
    /tmp/fm/bin/python scripts/distill_teacher.py        # about 5 minutes on CPU

Output: splits/teacher_tabicl_<split id>.json (committed, so `make train` needs no tabicl).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch  # before scikit-learn: the other order can crash on macOS (two OpenMP runtimes)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
N_FOLDS, SEED = 5, 42


def ids_sha(ids) -> str:
    return hashlib.sha256("\n".join(sorted(map(str, ids))).encode()).hexdigest()


def main() -> None:
    from importlib.metadata import version

    from sklearn.model_selection import StratifiedKFold
    from tabicl import TabICLClassifier

    from churn.config import load_config, load_schema
    from churn.data import clean, load_raw, load_split
    from churn.features import CATEGORICAL, ENGINEERED, NUMERIC_RAW, to_model_frame

    torch.set_num_threads(4)
    cfg = load_config(REPO / "configs/train.yaml")
    schema = load_schema(REPO / "configs/schema.yaml")
    df = clean(load_raw(REPO / cfg["data"]["csv"]))
    train, _val, _test = load_split(df, REPO / cfg["split"]["path"])  # teacher sees train only
    frame = to_model_frame(train)
    y = train["y"].to_numpy().astype(int)
    num = frame[NUMERIC_RAW + ENGINEERED].to_numpy(float)
    codes = [
        frame[c].map({v: i for i, v in enumerate(schema["categorical"][c])}).to_numpy(float)
        for c in CATEGORICAL
    ]
    A = np.hstack([num, np.stack(codes, 1)])
    oof = np.zeros(len(y))
    folds = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(A, y)
    for k, (fit_i, score_i) in enumerate(folds):
        model = TabICLClassifier(device="cpu", random_state=SEED).fit(A[fit_i], y[fit_i])
        p = np.clip(model.predict_proba(A[score_i])[:, 1], 1e-6, 1 - 1e-6)
        oof[score_i] = np.log(p / (1 - p))
        print(f"fold {k + 1}/{N_FOLDS} done", flush=True)
    ids = train["customerID"].astype(str).tolist()
    out = {
        "teacher": f"TabICL {version('tabicl')} (default checkpoint and settings)",
        "license": "BSD-3-Clause",
        "split_id": cfg["split"]["id"],
        "n_folds": N_FOLDS,
        "seed": SEED,
        "train_ids_sha256": ids_sha(ids),
        "note": "out-of-fold logits on the train split; val and test never seen",
        "logit": {i: round(float(v), 5) for i, v in zip(ids, oof, strict=True)},
    }
    path = REPO / f"splits/teacher_tabicl_{cfg['split']['id']}.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    from sklearn.metrics import average_precision_score

    print(f"wrote {path} ({len(ids)} rows); OOF AP on train {average_precision_score(y, oof):.4f}")


if __name__ == "__main__":
    main()
