import pytest

from churn.config import REPO_ROOT
from churn.data import clean, load_raw, make_split, validate
from churn.features import build_preprocessor, to_model_frame

CSV = REPO_ROOT / "data/raw/telco.csv"

pytestmark = [
    pytest.mark.real,
    pytest.mark.skipif(not CSV.exists(), reason="run `make data` first"),
]


@pytest.fixture(scope="module")
def real_df(schema):
    df = load_raw(CSV)
    validate(df, schema, strict=True)
    return clean(df)


def test_split_sizes_and_rates(real_df):
    split = make_split(real_df, seed=42)
    assert [len(split[k]) for k in ("train", "val", "test")] == [4930, 1056, 1057]
    by_id = real_df.set_index("customerID")["y"]
    for key in ("train", "val", "test"):
        assert abs(by_id.loc[split[key]].mean() - 0.265) <= 0.005


def test_preprocessor_width(real_df, schema):
    frame = to_model_frame(real_df)
    pre = build_preprocessor(schema).fit(frame)
    assert pre.transform(frame).shape[1] == 45
