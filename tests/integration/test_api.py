import math

import pytest

PREDICT_FIELDS = {
    "churn_score",
    "risk_level",
    "threshold",
    "model_version",
    "suggested_action",
    "main_reason",
    "second_action",
    "second_reason",
}


@pytest.fixture()
def client(make_client, bundle_type):
    with make_client(f"test-fixture-{bundle_type}") as c:
        yield c


def test_health_and_ready(client, bundle_type):
    assert client.get("/health").json() == {"status": "ok"}
    r = client.get("/ready")
    assert r.status_code == 200
    assert r.json() == {"status": "ready", "model_version": f"test-fixture-{bundle_type}"}


def test_predict(client, example, bundle_type):
    r = client.post("/predict", json=example)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == PREDICT_FIELDS
    assert 0 <= body["churn_score"] <= 1
    assert body["risk_level"] in {"low", "medium", "high"}
    assert body["model_version"] == f"test-fixture-{bundle_type}"
    assert isinstance(body["suggested_action"], str) and body["suggested_action"]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda b: b.pop("Contract"),
        lambda b: b.update(Contract="Ten year"),
        lambda b: b.update(extra_field=1),
        lambda b: b.update(tenure=73),
        lambda b: b.update(MonthlyCharges=0),
        lambda b: b.update(gender="Female"),
    ],
    ids=["missing", "unknown_category", "extra", "tenure_73", "monthly_zero", "audit_field"],
)
def test_invalid_body_422(client, example, mutate):
    body = dict(example)
    mutate(body)
    assert client.post("/predict", json=body).status_code == 422


def test_nan_is_422(client, example):
    raw = (
        '{"Partner": "No", "Dependents": "No", "tenure": 2, "PhoneService": "Yes", '
        '"MultipleLines": "No", "InternetService": "Fiber optic", "OnlineSecurity": "No", '
        '"OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No", '
        '"StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month", '
        '"PaperlessBilling": "Yes", "PaymentMethod": "Electronic check", '
        '"MonthlyCharges": NaN, "TotalCharges": 191.0}'
    )
    r = client.post("/predict", content=raw, headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_explain(client, example):
    r = client.post("/explain", json=example)
    assert r.status_code == 200
    body = r.json()
    assert len(body["contributions"]) == 5
    assert body["unit"] == "log-odds"
    assert math.isfinite(body["residual"])
    r3 = client.post("/explain?top_k=3", json=example).json()
    assert len(r3["contributions"]) == 3
    assert client.post("/explain?top_k=0", json=example).status_code == 422
    assert client.post("/explain?top_k=21", json=example).status_code == 422
    p = client.post("/predict", json=example).json()
    assert body["churn_score"] == pytest.approx(p["churn_score"])


@pytest.mark.parametrize("version", ["missing-version", "../etc", None])
def test_not_ready_returns_503_without_crash(make_client, example, version):
    with make_client(version) as c:
        assert c.get("/health").status_code == 200
        r = c.get("/ready")
        assert r.status_code == 503
        body = r.json()
        assert body["status"] == "not_ready" and body["error"]
        for path in ("/predict", "/explain"):
            r = c.post(path, json=example)
            assert r.status_code == 503
            assert r.json() == {"detail": "model bundle not loaded"}
        # Invalid body still gets 503 when no bundle is loaded.
        assert c.post("/predict", json={"bad": 1}).status_code == 503
        assert c.get("/metrics").status_code == 200


def test_explainer_failure_is_503(make_client, example, monkeypatch):
    import api.main

    def boom(*args, **kwargs):
        raise RuntimeError("explainer broke")

    monkeypatch.setattr(api.main, "explain_one", boom)
    with make_client("test-fixture-lr") as c:
        assert c.post("/explain", json=example).status_code == 503
        assert c.post("/predict", json=example).status_code == 200


def test_ui_page(client):
    r = client.get("/ui")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    # the form must send every field /predict expects
    from api.schemas import CustomerFeatures

    for field in CustomerFeatures.model_fields:
        assert f"{field}:" in r.text


def test_action_follows_main_reason(client, example, bundle_type):
    from churn import rules

    body = client.post("/predict", json=example).json()
    if bundle_type == "mlp" or body["risk_level"] == "low":
        assert body["main_reason"] is None  # rules only
        return
    assert body["main_reason"] in rules.REASON_ACTIONS
    assert body["suggested_action"] == rules.REASON_ACTIONS[body["main_reason"]]
    if body["second_action"] is not None:
        assert body["second_action"] == rules.REASON_ACTIONS[body["second_reason"]]
        assert body["second_action"] != body["suggested_action"]


def test_predict_survives_broken_explainer(make_client, example, monkeypatch):
    import api.main

    def boom(*args, **kwargs):
        raise RuntimeError("explainer down")

    monkeypatch.setattr(api.main, "reasons", boom)
    with make_client("test-fixture-xgb") as c:
        r = c.post("/predict", json=example)
    assert r.status_code == 200
    assert r.json()["main_reason"] is None


def test_customer_list(models_root, example, tmp_path):
    from fastapi.testclient import TestClient

    from api.main import create_app
    from api.settings import Settings

    header = "customerID,gender,SeniorCitizen," + ",".join(example) + ",Churn"
    rows = []
    for i, tenure in enumerate([1, 60]):
        values = example | {"tenure": tenure, "TotalCharges": ""}  # blank total = new customer
        rows.append(f"C-{i},Female,1," + ",".join(str(v) for v in values.values()) + ",No")
    csv = tmp_path / "customers.csv"
    csv.write_text("\n".join([header, *rows]) + "\n")

    settings = Settings(
        models_root=models_root, model_version="test-fixture-xgb", customers_csv=csv
    )
    with TestClient(create_app(settings)) as c:
        listed = c.get("/customers").json()
        detail = c.get("/customers/C-0").json()
        missing = c.get("/customers/nope").status_code

    assert {r["customerID"] for r in listed} == {"C-0", "C-1"}
    scores = [r["churn_score"] for r in listed]
    assert scores == sorted(scores, reverse=True)  # highest risk first
    for r in listed:  # audit and label columns never leave the API
        assert not {"gender", "SeniorCitizen", "Churn"} & set(r)
    assert set(detail) == set(example)
    assert detail["TotalCharges"] == 0.0
    assert missing == 404


def test_customer_list_not_configured(client):
    assert client.get("/customers").status_code == 404
