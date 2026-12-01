"""Raw data loading, validation, cleaning, manifest and the train/val/test split."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from churn.features import RAW_COLUMNS


class DataValidationError(Exception):
    def __init__(self, failures: list[str]):
        self.failures = failures
        super().__init__("data validation failed:\n" + "\n".join(failures))


def load_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return df.apply(lambda s: s.str.strip())


def _to_num(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip()
    return pd.to_numeric(s.where(s != "", None), errors="coerce")


def validate(df: pd.DataFrame, schema: dict, strict: bool = False) -> dict:
    """Run every check, collect every failure and raise once. Returns a report dict."""
    failures: list[str] = []
    expected_cols = list(schema["raw_columns"])
    cols = list(df.columns)
    if cols != expected_cols:
        missing = [c for c in expected_cols if c not in cols]
        extra = [c for c in cols if c not in expected_cols]
        failures.append(f"check1: columns differ (missing={missing}, extra={extra})")
    present = set(cols)

    tenure = _to_num(df["tenure"].astype(str)) if "tenure" in present else None
    monthly = _to_num(df["MonthlyCharges"].astype(str)) if "MonthlyCharges" in present else None
    total_raw = df["TotalCharges"].astype(str).str.strip() if "TotalCharges" in present else None
    total = _to_num(total_raw) if total_raw is not None else None
    blank_total = total_raw == "" if total_raw is not None else None

    for name, num, raw in (
        ("tenure", tenure, df.get("tenure")),
        ("MonthlyCharges", monthly, df.get("MonthlyCharges")),
    ):
        if num is not None and num.isna().any():
            bad = raw[num.isna()].unique()[:3].tolist()
            failures.append(f"check1: {name} has non-numeric values {bad}")
    if total is not None:
        bad_mask = total.isna() & ~blank_total
        if bad_mask.any():
            bad = total_raw[bad_mask].unique()[:3].tolist()
            failures.append(f"check1: TotalCharges has non-numeric values {bad}")

    id_col = schema["id"]
    if id_col in present:
        ids = df[id_col].astype(str)
        if (ids == "").any():
            failures.append(f"check2: {id_col} has empty values")
        if ids.duplicated().any():
            failures.append(f"check2: {id_col} has {int(ids.duplicated().sum())} duplicates")

    target = schema["target"]
    churn_rate = None
    if target["name"] in present:
        y = df[target["name"]].astype(str)
        allowed = {target["negative"], target["positive"]}
        bad = sorted(set(y.unique()) - allowed)
        if bad:
            failures.append(f"check3: {target['name']} has values outside {sorted(allowed)}: {bad}")
        churn_rate = float((y == target["positive"]).mean()) if len(y) else 0.0
        lo, hi = schema["data"]["churn_rate_range"]
        if not lo <= churn_rate <= hi:
            failures.append(f"check3: churn rate {churn_rate:.4f} outside [{lo}, {hi}]")

    allowed_values = {**schema["categorical"], **schema["audit_only"]}
    for col, values in allowed_values.items():
        if col not in present:
            continue
        bad = sorted(set(df[col].astype(str).unique()) - set(values))
        if bad:
            failures.append(f"check4: {col} has unknown values {bad[:5]}")

    rules = schema["numeric_raw"]
    if tenure is not None:
        t = tenure.dropna()
        r = rules["tenure"]
        if ((t % 1) != 0).any() or (t < r["min"]).any() or (t > r["max"]).any():
            failures.append(f"check5: tenure must be an integer in [{r['min']}, {r['max']}]")
    if monthly is not None:
        m = monthly.dropna()
        r = rules["MonthlyCharges"]
        if (m <= r["min_exclusive"]).any() or (m > r["max"]).any():
            failures.append(f"check5: MonthlyCharges must be in ({r['min_exclusive']}, {r['max']}]")
    if total is not None:
        if (total.dropna() < rules["TotalCharges"]["min"]).any():
            failures.append("check5: TotalCharges must be >= 0")

    n_blank = int(blank_total.sum()) if blank_total is not None else 0
    if blank_total is not None and tenure is not None:
        wrong = blank_total & (tenure != 0)
        if wrong.any():
            failures.append(f"check6: {int(wrong.sum())} blank TotalCharges with tenure != 0")

    n_churn = (
        int((df[target["name"]] == target["positive"]).sum()) if target["name"] in present else 0
    )
    if strict:
        exp = schema["data"]["expected"]
        got = {"n_rows": len(df), "n_churn": n_churn, "n_blank_total_charges": n_blank}
        for key, value in exp.items():
            if got[key] != value:
                failures.append(f"check7: {key} = {got[key]}, expected {value}")

    if failures:
        raise DataValidationError(failures)
    return {
        "n_rows": len(df),
        "n_churn": n_churn,
        "churn_rate": churn_rate,
        "n_blank_total_charges": n_blank,
    }


def clean(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["tenure"] = pd.to_numeric(out["tenure"]).astype("int64")
    out["MonthlyCharges"] = pd.to_numeric(out["MonthlyCharges"]).astype("float64")
    total = out["TotalCharges"].astype(str).str.strip()
    out["TotalCharges"] = pd.to_numeric(total.where(total != "", "0")).astype("float64")
    out["y"] = (out["Churn"] == "Yes").astype("int8")
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(csv_path: Path, df: pd.DataFrame, out: Path, url: str) -> dict:
    cleaned = clean(df)
    blank = int((df["TotalCharges"].astype(str).str.strip() == "").sum())
    manifest = {
        "url": url,
        "sha256": sha256_file(csv_path),
        "n_bytes": Path(csv_path).stat().st_size,
        "n_rows": int(len(df)),
        "n_churn": int(cleaned["y"].sum()),
        "churn_rate": round(float(cleaned["y"].mean()), 6),
        "n_blank_total_charges": blank,
        "n_dup_features": int(cleaned[RAW_COLUMNS].duplicated().sum()),
        "recorded_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def make_split(df: pd.DataFrame, seed: int = 42, out: Path | None = None) -> dict:
    data = df.sort_values("customerID").reset_index(drop=True)
    y = (data["Churn"] == "Yes").astype(int).to_numpy() if "Churn" in data else data["y"]
    n = len(data)
    n_test = math.ceil(0.15 * n)
    n_val = math.floor(0.15 * n)
    ids = data["customerID"].to_numpy()
    rest_ids, test_ids, rest_y, _ = train_test_split(
        ids, y, test_size=n_test, stratify=y, random_state=seed
    )
    train_ids, val_ids = train_test_split(
        rest_ids, test_size=n_val, stratify=rest_y, random_state=seed
    )
    split = {
        "split_id": "split_v1",
        "seed": seed,
        "n": n,
        "train": sorted(map(str, train_ids)),
        "val": sorted(map(str, val_ids)),
        "test": sorted(map(str, test_ids)),
    }
    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(split, sort_keys=True) + "\n")
    return split


def load_split(df: pd.DataFrame, path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    split = json.loads(Path(path).read_text())
    indexed = df.set_index("customerID", drop=False)
    parts = []
    for key in ("train", "val", "test"):
        ids = split[key]
        missing = np.setdiff1d(ids, indexed.index.to_numpy())
        if len(missing):
            raise KeyError(f"split {key} has {len(missing)} ids missing from the data")
        parts.append(indexed.loc[sorted(ids)].reset_index(drop=True))
    return parts[0], parts[1], parts[2]
