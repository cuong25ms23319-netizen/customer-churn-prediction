import math

import numpy as np
import pytest

from churn import drift
from churn.features import CATEGORICAL, NUMERIC_RAW


@pytest.fixture()
def reference(synthetic_split, schema):
    train, val, _ = synthetic_split
    scores = np.linspace(0.01, 0.99, len(val))
    return drift.build_reference(train, scores, schema)


def test_reference_covers_every_field_and_sums_to_one(reference):
    assert set(reference["features"]) == {*NUMERIC_RAW, *CATEGORICAL, drift.SCORE_FEATURE}
    for spec in reference["features"].values():
        assert math.isclose(sum(spec["shares"].values()), 1.0, abs_tol=1e-9)
    assert reference["features"]["_score"]["edges"] == drift.SCORE_EDGES
    # aggregate shares only: no customer value is stored
    assert "customerID" not in str(reference)


def test_numeric_bins_are_right_closed():
    edges = [10.0, 20.0]
    assert drift._numeric_bin(-5, edges) == "b00"
    assert drift._numeric_bin(10.0, edges) == "b00"
    assert drift._numeric_bin(10.01, edges) == "b01"
    assert drift._numeric_bin(1e9, edges) == "b02"  # out of the training range: last bin


def test_bin_row_uses_reference_bins(reference, example):
    bins = drift.bin_row(example, 0.42, reference)
    assert bins["Contract"] == example["Contract"]
    assert bins["_score"] == "b04"
    for f in NUMERIC_RAW:
        assert bins[f] in reference["features"][f]["shares"]


def test_psi_zero_for_identical_and_large_for_shift():
    q = {"a": 0.5, "b": 0.5}
    assert drift.psi(q, q) == 0
    shifted = drift.psi({"a": 1.0, "b": 0.0}, q)
    assert math.isclose(shifted, 4.60431846666895, rel_tol=1e-9)  # same value as the promtool test
    assert drift.status(shifted) == "drift"
    assert drift.status(0.15) == "watch" and drift.status(0.01) == "stable"


def test_psi_frame_stable_on_training_rows_and_drifts_on_shift(synthetic_split, reference):
    train, _, _ = synthetic_split
    scores = np.linspace(0.01, 0.99, len(train))
    same = drift.psi_frame(train, scores, reference)
    assert max(v for k, v in same.items() if k != "_score") < 1e-9
    shifted = train.assign(Contract="Month-to-month", tenure=1)
    moved = drift.psi_frame(shifted, scores, reference)
    assert moved["Contract"] > drift.PSI_ALERT and moved["tenure"] > drift.PSI_ALERT


def test_load_reference_missing_is_none(tmp_path):
    assert drift.load_reference(tmp_path) is None


def test_bundle_carries_reference(models_root):
    from churn.bundle import load_bundle

    bundle = load_bundle(models_root / "test-fixture-xgb")
    assert bundle.reference is not None
    assert (models_root / "test-fixture-xgb" / drift.REFERENCE_FILE).stat().st_mode & 0o044


def test_report_cli(tmp_path, models_root, synthetic_df, monkeypatch, capsys):
    monkeypatch.setenv("MODELS_ROOT", str(models_root))
    csv = tmp_path / "batch.csv"
    synthetic_df.to_csv(csv, index=False)
    assert drift.main(["report", "--version", "test-fixture-lr", "--csv", str(csv)]) == 0
    out = capsys.readouterr().out
    assert "| Contract |" in out and "| _score |" in out


def test_shares_fill_missing_bins():
    assert drift._shares(["a", "a"], ["a", "b"]) == {"a": 1.0, "b": 0.0}
