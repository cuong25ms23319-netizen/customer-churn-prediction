import json
from pathlib import Path

import pytest

from churn.config import REPO_ROOT, load_config, load_schema
from churn.data import clean, make_split
from churn.synthetic import build_fixture_bundles, make_synthetic

BUNDLE_TYPES = ["lr", "xgb", "mlp"]


@pytest.fixture(scope="session")
def schema() -> dict:
    return load_schema()


@pytest.fixture(scope="session")
def fixture_cfg() -> dict:
    return load_config(REPO_ROOT / "configs/fixture.yaml")


@pytest.fixture()
def synthetic_df(schema):
    return make_synthetic(schema, n=300, seed=0)


@pytest.fixture(scope="session")
def synthetic_split(schema):
    df = clean(make_synthetic(schema, n=300, seed=0))
    split = make_split(df, seed=42)
    by_id = df.set_index("customerID", drop=False)
    parts = [by_id.loc[split[k]].reset_index(drop=True) for k in ("train", "val", "test")]
    return parts[0], parts[1], parts[2]


@pytest.fixture(scope="session")
def models_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("models")
    build_fixture_bundles(root, types=tuple(BUNDLE_TYPES))
    return root


@pytest.fixture(params=BUNDLE_TYPES)
def bundle_type(request) -> str:
    return request.param


@pytest.fixture(scope="session")
def example() -> dict:
    return json.loads((REPO_ROOT / "examples/customer.json").read_text())


@pytest.fixture()
def make_client(models_root):
    from fastapi.testclient import TestClient

    from api.main import create_app
    from api.settings import Settings

    def factory(version: str | None, root: Path | None = None) -> TestClient:
        settings = Settings(models_root=root or models_root, model_version=version)
        return TestClient(create_app(settings))

    return factory
