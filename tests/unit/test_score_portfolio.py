import importlib.util

from churn.config import REPO_ROOT

spec = importlib.util.spec_from_file_location(
    "score_portfolio", REPO_ROOT / "scripts/score_portfolio.py"
)
sp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sp)


def _row(**over):
    row = {
        "customerID": "0001-ABCD",
        "gender": "Female",
        "SeniorCitizen": "1",
        "Partner": "No",
        "Dependents": "No",
        "tenure": "0",
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": "50.5",
        "TotalCharges": " ",
        "Churn": "No",
    }
    row.update(over)
    return row


def test_request_has_17_fields_and_no_identity_or_sensitive_columns():
    body = sp.to_request(_row())
    assert len(body) == 17
    assert not {"customerID", "gender", "SeniorCitizen", "Churn"} & set(body)
    assert body["tenure"] == 0 and body["MonthlyCharges"] == 50.5
    assert body["TotalCharges"] == 0.0


def test_total_charges_parsed():
    assert sp.to_request(_row(tenure="3", TotalCharges="151.5"))["TotalCharges"] == 151.5


def test_request_matches_api_schema():
    from api.schemas import CustomerFeatures

    CustomerFeatures(**sp.to_request(_row()))
