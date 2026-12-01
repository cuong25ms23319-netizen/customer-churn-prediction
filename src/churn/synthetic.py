"""Synthetic raw data and fixture bundles for tests (never real customers)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from churn.config import REPO_ROOT, load_config, load_schema

FIXTURE_CONFIG = REPO_ROOT / "configs/fixture.yaml"


def make_synthetic(schema: dict, n: int = 300, seed: int = 0) -> pd.DataFrame:
    """The 21 raw columns as strings; passes validate(strict=False); churn rate exactly 0.27."""
    rng = np.random.default_rng(seed)
    ids = np.array([f"SYN-{i:05d}" for i in range(1, n + 1)])
    data: dict[str, np.ndarray] = {"customerID": ids}
    for col, values in schema["audit_only"].items():
        data[col] = rng.choice(values, size=n)
    for col, values in schema["categorical"].items():
        data[col] = rng.choice(values, size=n)
    # Keep the service columns internally consistent (no phone -> "No phone service", etc.).
    no_phone = data["PhoneService"] == "No"
    data["MultipleLines"] = np.where(
        no_phone, "No phone service", rng.choice(["No", "Yes"], size=n)
    )
    no_net = data["InternetService"] == "No"
    for col in (
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ):
        data[col] = np.where(no_net, "No internet service", rng.choice(["No", "Yes"], size=n))

    tenure = rng.integers(0, 73, size=n)
    monthly = np.round(rng.uniform(18, 120, size=n), 2)
    total = np.round(tenure * monthly * rng.uniform(0.9, 1.1, size=n), 2)
    data["tenure"] = tenure.astype(str)
    data["MonthlyCharges"] = monthly.astype(str)
    data["TotalCharges"] = np.where(tenure == 0, " ", total.astype(str))

    score = (
        1.5 * (data["Contract"] == "Month-to-month")
        + 1.0 * (tenure < 12)
        + 0.8 * (data["InternetService"] == "Fiber optic")
        + rng.normal(0, 0.6, size=n)
    )
    n_pos = int(round(0.27 * n))
    churn = np.full(n, "No", dtype=object)
    churn[np.argsort(-score, kind="stable")[:n_pos]] = "Yes"
    data["Churn"] = churn

    df = pd.DataFrame({c: data[c] for c in schema["raw_columns"]})
    return df.astype(str)


def build_fixture_bundles(models_root: Path, types=("lr", "xgb", "mlp")) -> list[Path]:
    """Write test-fixture-<type> bundles via the real training code on synthetic data."""
    from churn.data import clean, make_split
    from churn.train import build_bundle

    schema = load_schema()
    cfg = load_config(FIXTURE_CONFIG)
    df = clean(make_synthetic(schema, n=300, seed=0))
    split = make_split(df, seed=cfg["seed"])
    by_id = df.set_index("customerID", drop=False)
    train_df = by_id.loc[split["train"]].reset_index(drop=True)
    val_df = by_id.loc[split["val"]].reset_index(drop=True)
    paths = []
    for model_type in types:
        paths.append(
            build_bundle(
                train_df,
                val_df,
                cfg,
                schema,
                version=f"test-fixture-{model_type}",
                models_root=Path(models_root),
                model=model_type,
                force=True,
            )
        )
    return paths
