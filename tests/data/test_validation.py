import pytest

from churn.data import DataValidationError, clean, validate


def test_synthetic_frame_passes(schema, synthetic_df):
    report = validate(synthetic_df, schema)
    assert report["n_rows"] == 300
    assert report["churn_rate"] == pytest.approx(0.27)


def _set(df, col, value, row=0):
    df = df.copy()
    df.loc[row, col] = value
    return df


def _tenure_nonzero_row(df):
    return int(df.index[df["tenure"] != "0"][0])


@pytest.mark.parametrize(
    "mutate,check",
    [
        (lambda df: df.drop(columns=["Contract"]), "check1"),
        (lambda df: _set(df, "Churn", "Maybe"), "check3"),
        (lambda df: _set(df, "customerID", df.loc[1, "customerID"]), "check2"),
        (lambda df: _set(df, "TotalCharges", "abc"), "check1"),
        (lambda df: _set(df, "TotalCharges", " ", _tenure_nonzero_row(df)), "check6"),
        (lambda df: _set(df, "Contract", "Ten year"), "check4"),
        (lambda df: _set(df, "tenure", "73"), "check5"),
        (lambda df: df.assign(Churn="Yes"), "check3"),
    ],
    ids=[
        "missing_column",
        "extra_target_value",
        "duplicate_id",
        "non_numeric_total",
        "blank_total_with_tenure",
        "unknown_category",
        "tenure_73",
        "churn_rate_out_of_range",
    ],
)
def test_defects_raise_naming_check(schema, synthetic_df, mutate, check):
    with pytest.raises(DataValidationError) as err:
        validate(mutate(synthetic_df), schema)
    assert any(f.startswith(check) for f in err.value.failures), err.value.failures


def test_two_defects_two_failures(schema, synthetic_df):
    df = _set(_set(synthetic_df, "Contract", "Ten year"), "tenure", "73", row=1)
    with pytest.raises(DataValidationError) as err:
        validate(df, schema)
    assert len(err.value.failures) == 2


def test_strict_counts(schema, synthetic_df):
    with pytest.raises(DataValidationError) as err:
        validate(synthetic_df, schema, strict=True)
    assert all(f.startswith("check7") for f in err.value.failures)


def test_clean_blank_total_is_zero(synthetic_df):
    blank = synthetic_df["TotalCharges"].str.strip() == ""
    assert blank.any()
    df = clean(synthetic_df)
    assert (df.loc[blank, "TotalCharges"] == 0.0).all()
    assert df["y"].dtype == "int8"
    assert {"gender", "SeniorCitizen"} <= set(df.columns)
