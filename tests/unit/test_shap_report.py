import importlib.util

import pandas as pd

from churn.config import REPO_ROOT

spec = importlib.util.spec_from_file_location("shap_report", REPO_ROOT / "scripts/shap_report.py")
sr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sr)


def test_contract_is_coloured_in_order():
    features = pd.DataFrame(
        {"Contract": ["Two year", "Month-to-month", "One year"], "tenure": [1, 2, 3]}
    )
    colors = sr.color_values(features)
    assert colors["Contract"].tolist() == [2.0, 0.0, 1.0]
    assert colors["tenure"].tolist() == [1.0, 2.0, 3.0]


def test_first_safe_month():
    features = pd.DataFrame({"tenure": [1, 2, 3, 4]})
    sv = pd.DataFrame({"tenure": [0.5, 0.2, -0.1, -0.3]})
    assert sr.first_safe_month(sv, features) == 3


def test_senior_gap_uses_only_customers_who_stayed():
    val = pd.DataFrame({"y": [0, 0, 1], "SeniorCitizen": ["1", "0", "1"]})
    sv = pd.DataFrame({"Contract": [0.5, 0.1, 9.0]})  # the churner (9.0) must be ignored
    assert sr.senior_gap(sv, val)["Contract"] == 0.4
