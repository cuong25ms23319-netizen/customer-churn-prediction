import json
import shutil

import numpy as np
import pandas as pd
import pytest
import torch

from churn.bundle import BundleError, load_bundle, predict_proba, save_bundle
from churn.train import VersionExistsError, build_bundle, predict_logit


def test_round_trip_reproduces_validation_scores(models_root, bundle_type, synthetic_split):
    _, val_df, _ = synthetic_split
    bundle = load_bundle(models_root / f"test-fixture-{bundle_type}")
    names = {"preprocessor.joblib", "background.npy", "metadata.json"}
    names.add("model.pt" if bundle_type == "mlp" else "model.joblib")
    assert names <= {p.name for p in bundle_dir(models_root, bundle_type).iterdir()}
    p1 = predict_proba(bundle, val_df)
    p2 = predict_proba(load_bundle(bundle_dir(models_root, bundle_type)), val_df)
    assert ((p1 >= 0) & (p1 <= 1)).all()
    np.testing.assert_allclose(p1, p2, atol=1e-6)
    meta = bundle.metadata
    golden = predict_proba(bundle, pd.DataFrame([g["input"] for g in meta["golden"]]))
    np.testing.assert_allclose(golden, [g["churn_score"] for g in meta["golden"]], atol=1e-6)
    assert bundle.background.shape == (100, meta["input_dim"])
    assert meta["input_dim"] == 45 and meta["model_type"] == bundle_type


def bundle_dir(root, bundle_type):
    return root / f"test-fixture-{bundle_type}"


@pytest.fixture()
def bundle_copy(models_root, bundle_type, tmp_path):
    def make(version: str = None):
        version = version or f"test-fixture-{bundle_type}"
        dst = tmp_path / version
        shutil.copytree(bundle_dir(models_root, bundle_type), dst)
        return dst

    return make


def _edit_meta(path, fn):
    meta = json.loads((path / "metadata.json").read_text())
    fn(meta)
    (path / "metadata.json").write_text(json.dumps(meta))


@pytest.mark.parametrize(
    "case,match",
    [
        ("missing_key", "missing keys"),
        ("missing_file", "missing"),
        ("input_dim", "input_dim"),
        ("feature_version", "feature_version"),
        ("version_name", "directory"),
        ("categories", "categories"),
        ("golden", "golden"),
    ],
)
def test_load_failures(bundle_copy, bundle_type, case, match):
    path = bundle_copy()
    if case == "missing_key":
        _edit_meta(path, lambda m: m.pop("calibration"))
    elif case == "missing_file":
        (path / "background.npy").unlink()
    elif case == "input_dim":
        _edit_meta(path, lambda m: m.update(input_dim=44))
    elif case == "feature_version":
        _edit_meta(path, lambda m: m.update(feature_version=99))
    elif case == "version_name":
        _edit_meta(path, lambda m: m.update(version="other"))
    elif case == "categories":
        _edit_meta(path, lambda m: m["categories"]["Contract"].reverse())
    elif case == "golden":
        _edit_meta(
            path, lambda m: m["golden"][0].update(churn_score=m["golden"][0]["churn_score"] + 1e-4)
        )
    with pytest.raises(BundleError, match=match):
        load_bundle(path)


def test_missing_directory_is_bundle_error(tmp_path):
    with pytest.raises(BundleError):
        load_bundle(tmp_path / "nope")


def test_pickled_module_model_pt_is_refused(models_root, tmp_path):
    path = tmp_path / "test-fixture-mlp"
    shutil.copytree(bundle_dir(models_root, "mlp"), path)
    good = load_bundle(path)
    torch.save(good.model, path / "model.pt")  # whole module, not a state_dict
    with pytest.raises(BundleError, match="state_dict"):
        load_bundle(path)


def test_predict_proba_deterministic(models_root, bundle_type, synthetic_split):
    _, val_df, _ = synthetic_split
    bundle = load_bundle(bundle_dir(models_root, bundle_type))
    np.testing.assert_array_equal(predict_proba(bundle, val_df), predict_proba(bundle, val_df))
    assert predict_logit(bundle.model, np.zeros((2, 45), dtype=np.float32)).shape == (2,)


def test_existing_version_refused_without_force(models_root, synthetic_split, fixture_cfg, schema):
    train_df, val_df, _ = synthetic_split
    with pytest.raises(VersionExistsError):
        build_bundle(train_df, val_df, fixture_cfg, schema, "test-fixture-lr", models_root, "lr")


def test_save_bundle_requires_keys(models_root, tmp_path):
    bundle = load_bundle(bundle_dir(models_root, "lr"))
    meta = dict(bundle.metadata)
    meta.pop("golden")
    with pytest.raises(BundleError, match="missing keys"):
        save_bundle(
            tmp_path / "x", bundle.preprocessor, bundle.model, "lr", meta, bundle.background
        )
    assert not (tmp_path / "x").exists()


def test_bundle_is_readable_by_other_users(models_root, bundle_type):
    """The api container runs as uid 1000 and mounts models/ read-only (CI container smoke)."""
    import stat

    root = models_root / f"test-fixture-{bundle_type}"
    for path in [root, *root.rglob("*")]:
        mode = stat.S_IMODE(path.stat().st_mode)
        need = 0o005 if path.is_dir() else 0o004
        assert mode & need == need, f"{path} mode {oct(mode)}"
