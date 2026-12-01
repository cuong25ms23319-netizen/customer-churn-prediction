import pytest

from churn.data import clean, load_split, make_split


def test_split_sizes_disjoint_exhaustive(synthetic_df):
    df = clean(synthetic_df)
    split = make_split(df, seed=42)
    tr, va, te = set(split["train"]), set(split["val"]), set(split["test"])
    assert not tr & va and not tr & te and not va & te
    assert tr | va | te == set(df["customerID"])
    assert len(te) == 45  # ceil(0.15 * 300)
    assert len(va) == 45  # floor(0.15 * 300)
    assert len(tr) == 210


def test_split_is_stratified(synthetic_df):
    df = clean(synthetic_df)
    split = make_split(df, seed=42)
    rate = df["y"].mean()
    by_id = df.set_index("customerID")["y"]
    for key in ("train", "val", "test"):
        assert abs(by_id.loc[split[key]].mean() - rate) <= 0.02


def test_split_json_is_byte_identical(synthetic_df, tmp_path):
    df = clean(synthetic_df)
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    make_split(df, seed=42, out=a)
    make_split(df.sample(frac=1, random_state=1), seed=42, out=b)
    assert a.read_bytes() == b.read_bytes()


def test_load_split_round_trip_and_missing_id(synthetic_df, tmp_path):
    df = clean(synthetic_df)
    path = tmp_path / "split.json"
    make_split(df, seed=42, out=path)
    tr, va, te = load_split(df, path)
    assert len(tr) + len(va) + len(te) == len(df)
    with pytest.raises(KeyError):
        load_split(df.iloc[1:], path)
